"""Free-boundary equilibria from the three plasma-vacuum interface conditions.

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
half of the steps in the boundary's Fourier coefficients only slide points
along the surface, and change the rows through the finite Fourier resolution
alone.  No extra rows fix the angle, so none bias the interface conditions.
The fit goes to a stationary point of the cost ``1/2 |r|^2`` in every
coefficient near its start, the *gauge-free root*: no choice of poloidal angle
enters it.  The cost is nearly flat along the sliding steps, where ``J^T J``
misjudges it, so the search needs the full Hessian ``J^T J + S`` at the end
(:meth:`InterfaceFit.root`).

The rows come in two parts (:class:`InterfaceFit`): the equilibrium's data on
the interface, differentiated by :func:`vmex.core.optimize.make_problem`, and
explicit rows from that data and the external field.  The field is an argument
of the second part, so a new coil set needs no new compilation; the coil
derivative of the root is :mod:`vmex.core.freeboundary_three_terms_design`'s.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any

import numpy as np

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from . import virtual_casing as vc
from .device import AUTO
from .input import VmecInput

#: The interior is solved this many modes above the boundary, in ``mpol`` and ``ntor`` alike.
INTERIOR_EXTRA = 2
#: Accuracy target, in digits, of the virtual-casing plan's singular patch.
VC_DIGITS = 4
#: First radius of the trust region.  This and the distances below are in the boundary's ESS-scaled coordinates.
RADIUS = 0.1
#: A step is taken when it lowers the cost by at least this share of the predicted decrease.
ACCEPT = 0.1
#: The curvature ``S`` is out of date when a step's actual decrease misses the predicted one by more than this fraction.
MODEL_ERROR = 0.5
#: Measuring ``S`` costs 25 Jacobians or more, so an out-of-date one is used for at least this many passes first.
S_PASSES = 10
#: The last Newton steps need an ``S`` measured within this distance of the boundary.
S_RANGE = 1e-5
#: Noise of the rows at first, ``|dr|`` between two solves of one boundary.  It hides a decrease of the cost below
#: ``|r| |dr|``.
ROW_NOISE = 4e-13
#: The root is converged once the full Newton step is below this size, or below ``S_RANGE`` and more than half the last
#: one with the same ``S``, which is the gradient's own noise.
STEP_TOL = 1e-10
#: Central-difference step of the curvature probes, relative to each boundary coordinate's ESS scale.
PROBE_STEP = 1e-4
#: Boundary directions pushed through the rows at once by the Jacobians, which bounds their memory.
COLUMN_BATCH = 16


@dataclass(frozen=True)
class ThreeTermsConfig:
    """Configuration of the three-term free boundary.

    ``grid`` is the number of interface points per direction over one field
    period; the virtual-casing quadrature is ``(4 nfp grid, 2 grid)``.
    ``max_steps`` bounds the passes of the search (:meth:`InterfaceFit.root`).
    """

    grid: int = 48
    max_steps: int = 100

    @classmethod
    def from_input(cls, inp: Any) -> "ThreeTermsConfig | None":
        """The solve a deck requests (``LTHREE_TERMS``), else ``None``."""
        return cls() if bool(getattr(inp, "lthree_terms", False)) else None

    def __post_init__(self) -> None:
        if int(self.grid) < 4:
            raise ValueError("grid must be at least 4")
        if int(self.max_steps) < 1:
            raise ValueError("max_steps must be at least 1")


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
    the solution.  ``converged`` says the Newton steps reached a minimum of the
    cost (:data:`STEP_TOL`); it need not be the free boundary, so check
    ``residuals`` too.  ``input`` is the free boundary as a fixed-boundary deck
    at the interior's resolution and ``equilibrium`` its equilibrium; ``cost``
    is ``1/2 |r|^2`` there, after ``nfev`` trial boundaries and ``njev``
    Jacobians.
    """

    residuals: vc.InterfaceReport
    converged: bool
    message: str
    cost: float
    nfev: int
    njev: int
    input: Any = field(repr=False, default=None)
    equilibrium: Any = field(repr=False, default=None)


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
    ``xyz -> B`` callable); without it the deck's mgrid is read.  An mgrid
    table is always interpolated tricubically, since virtual casing samples
    the field between its planes.  ``device`` places the implicit Jacobians;
    ``verbose`` prints the steps.
    """
    from .._compat import require_x64
    from .freeboundary import _resolve_mgrid
    from .mgrid import MgridField

    require_x64()
    config = ThreeTermsConfig() if config is None else config
    if external_field is None:
        external_field = MgridField.from_input(inp, _resolve_mgrid(inp, mgrid_path))
    if isinstance(external_field, MgridField):
        external_field = replace(external_field, order=3)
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
    interface data ``q(b)``, ``rows(q, x)`` the rows from that data (compiled,
    with ``x`` an argument) and ``state_runtime_status(b)`` the traceable
    equilibrium of a boundary and its status, 0 when its derivative is
    certified.
    """

    def __init__(self, inp: VmecInput, field_from_parameters, config: ThreeTermsConfig, *,
                 initial_boundary: VmecInput | None = None, device: Any = AUTO):
        from .freeboundary import _vacuum_scalars
        from .optimize import make_problem

        deck, first = _starting_equilibrium(inp, initial_boundary)
        grid, nfp = int(config.grid), int(deck.nfp)
        surface = vc.surface_field_data_from_state(deck, first.state, runtime=first.runtime, nphi=grid, ntheta=grid)
        precision = vc.plan_vc_precision(surface, digits=VC_DIGITS, quad_nt=4 * nfp * grid, quad_np=2 * grid)
        phi, axis = jnp.asarray(surface.phi), _axis_loop(first.wout)
        vector, scalar = (3, grid, grid), (grid, grid)
        shapes = dict(gamma=vector, normal=vector, B_plasma=vector, B_in=vector, weights=scalar, G=())
        _, unpack = ravel_pytree({name: jnp.zeros(shape) for name, shape in shapes.items()})

        def data(state, runtime):  # the equilibrium's interface data as one vector; the field does not enter it
            s = vc.surface_field_data_from_state(deck, state, runtime=runtime, nphi=grid, ntheta=grid)
            i = vc.PlasmaVacuumInterface.from_surface_data(s, digits=VC_DIGITS, precision=precision)
            G = jnp.abs(_vacuum_scalars(state, runtime)[1])
            return ravel_pytree(dict(gamma=i.gamma, normal=i.normal, B_plasma=i.B_plasma, B_in=i.B_in,
                                     weights=i.weights, G=G))[0]

        def data_columns(equilibrium, point, tangents):  # d data / d point along every tangent, one field pass for all
            def source(*point):  # everything but the plasma's field, which is then dead code
                d = unpack(data(*equilibrium(*point)))
                return {name: value for name, value in d.items() if name != "B_plasma"}

            d = source(*point)
            columns = jax.lax.map(lambda t: jax.jvp(source, point, t)[1], tangents)
            columns["B_plasma"] = vc.plasma_field_columns(
                d["gamma"], d["B_in"], columns["gamma"], columns["B_in"], nfp=nfp, digits=VC_DIGITS, precision=precision)
            return jax.vmap(lambda d: ravel_pytree(d)[0])(columns)

        data.columns = data_columns

        def interface(q):
            d = unpack(q)
            return vc.PlasmaVacuumInterface(
                gamma=d["gamma"], normal=d["normal"], weights=d["weights"], phi_grid=phi,
                Bn_plasma=jnp.sum(d["B_plasma"] * d["normal"], axis=0), B_plasma=d["B_plasma"],
                Bin_mag2=jnp.sum(d["B_in"]**2, axis=0), p_edge=0.0, nfp=nfp, B_in=d["B_in"])

        def rows(q, x):
            external_field, surface = field_from_parameters(x), interface(q)
            G, G_coil = unpack(q)["G"], jnp.abs(_net_current(external_field, *axis))
            return jnp.concatenate([(jnp.sqrt(surface.weights)[None] * surface.residual_rows(external_field)).ravel(),
                                    ((G - G_coil) / G_coil)[None]])

        def columns(function, q, Q, batch=COLUMN_BATCH):  # derivative along Q's columns, one by one if batch is None
            return jax.lax.map(lambda dq: jax.jvp(function, (q,), (dq,))[1], Q.T, batch_size=batch).T

        self.config, self.deck, self.max_mode = config, deck, (int(inp.mpol) - 1, int(inp.ntor))
        self.field_from_parameters, self.interface = field_from_parameters, interface
        self.problem = make_problem(deck, objective_terms=[(data, 0.0, 1.0)], max_mode=self.max_mode,
                                    vary_major_radius=True, solve_kwargs=dict(hot_restart_m0="shift"),
                                    restart_from=first, device=device)
        self.x0, self.scales = self.problem.x0.copy(), self.problem.scales.copy()
        self.state_runtime_status = state_runtime_status = self.problem.metadata["jax_state_runtime_status"]
        data_of = self.problem.metadata["jax_residual_from_state"]
        grad_q = jax.grad(lambda q, x, r: jnp.vdot(r, rows(q, x)))

        def probe(b, c):  # c . q(b), and the equilibrium's status: 0 when its derivative is certified
            state, runtime, status = state_runtime_status(b)
            return jnp.vdot(c, data_of(state, runtime)), status

        self.rows = jax.jit(rows)
        self._row_jacobian = jax.jit(lambda q, Q, x: columns(lambda z: rows(z, x), q, Q))
        self._row_curvature = jax.jit(lambda q, Q, x, r: Q.T @ columns(lambda z: grad_q(z, x, r), q, Q, batch=None))
        self._grad_q, self._probe = jax.jit(grad_q), jax.jit(jax.grad(probe, has_aux=True))
        self._points = jax.jit(_boundary_points(deck, self.max_mode))
        self._displacement = np.asarray(jax.jacfwd(self._points)(jnp.asarray(self.x0), 0.0))  # (2, points, b.size)

    def data(self, b):
        """The interface data at the boundary ``b``, or ``None`` where it has no certified equilibrium."""
        b = np.asarray(b, dtype=float)
        q = self.problem.residual(b)
        return jnp.asarray(q) if self.problem.metadata["certified_trial"](b) else None

    def cost(self, b, x) -> float:
        """The cost ``1/2 |r|^2`` at the boundary ``b``, infinite where its equilibrium or its rows fail."""
        q = self.data(b)
        cost = np.inf if q is None else 0.5 * float(np.sum(np.asarray(self.rows(q, x)) ** 2))
        return cost if np.isfinite(cost) else np.inf

    def linearize(self, b, x) -> SimpleNamespace:
        """The rows ``r`` at the boundary ``b`` to first order: ``b``, the interface data ``q``, ``Q = dq/db``, ``r``,
        ``J = dr/db``, the ``cost`` and its ``gradient`` ``J^T r``."""
        from .errors import VmecConvergenceError

        b = np.asarray(b, dtype=float)
        q = self.data(b)
        if q is None:
            raise VmecConvergenceError("the boundary has no converged fixed-boundary equilibrium")
        Q, r = jnp.asarray(self.problem.residual_jac(b)), self.rows(q, x)
        J, r_host = np.asarray(self._row_jacobian(q, Q, x)), np.asarray(r)
        return SimpleNamespace(b=b, q=q, Q=Q, r=r, J=J, cost=0.5 * float(r_host @ r_host), gradient=J.T @ r_host)

    def measure_curvature(self, point, x) -> np.ndarray:
        """``S = sum_i r_i Hess_b r_i`` at a :meth:`linearize` point, which makes ``J^T J + S`` the cost's Hessian.

        With ``r`` held fixed and ``c = grad_q (r . rows)``,
        ``S = Q^T Hess_q (r . rows) Q + sum_k c_k Hess_b q_k``.  The first part,
        the curvature of the explicit rows, is exact.  The second, that of the
        interface data, is a central difference of ``grad_b (c . q)``: two
        equilibria and their adjoints for each boundary coordinate, at
        :data:`PROBE_STEP` of its ESS scale.  The two parts are large along the
        sliding steps and nearly cancel there, so ``S`` is kept whole.
        """
        from .errors import VmecConvergenceError

        S, c = np.array(self._row_curvature(point.q, point.Q, x, point.r)), self._grad_q(point.q, x, point.r)
        for k, h in enumerate(PROBE_STEP * self.scales):
            step = np.zeros_like(point.b)
            step[k] = h
            plus, plus_status = self._probe(jnp.asarray(point.b + step), c)
            minus, minus_status = self._probe(jnp.asarray(point.b - step), c)
            S[:, k] += (np.asarray(plus) - np.asarray(minus)) / (2.0 * h)
            if int(plus_status) or int(minus_status) or not np.all(np.isfinite(S[:, k])):
                raise VmecConvergenceError("the curvature needs the equilibria next to the boundary, and one failed")
        return 0.5 * (S + S.T)

    def retract(self, b, p) -> np.ndarray:
        """The boundary ``b`` moved by the step ``p``, whose sliding part is applied as an exact shift of the angle.

        On a grid of one field period the step's displacement splits into
        ``f X_theta``, its part along the poloidal tangent, and the rest.  The
        tangent part is applied as the shift ``theta -> theta + f``, the rest is
        added at the old angles, and the result is fitted on the coordinates.
        For ``f = 0`` this is ``b + p``; otherwise it differs at second order,
        since a straight step along the tangent leaves the surface.
        """
        b, p = np.asarray(b, dtype=float), np.asarray(p, dtype=float)
        position, tangent = jax.jvp(lambda shift: self._points(b, shift), (0.0,), (1.0,))
        (R0, Z0), (R_t, Z_t) = np.asarray(position), np.asarray(tangent)
        dR, dZ = self._displacement @ p
        f = (dR * R_t + dZ * Z_t) / (R_t**2 + Z_t**2)
        R1, Z1 = np.asarray(self._points(b, jnp.asarray(f)))
        target = np.r_[R1 + dR - f * R_t - R0, Z1 + dZ - f * Z_t - Z0]
        return b + np.linalg.lstsq(self._displacement.reshape(-1, b.size), target, rcond=None)[0]

    def root(self, b, x, S=0.0, *, verbose: bool = False) -> SimpleNamespace:
        """The gauge-free root from the boundary ``b`` in the field of ``x``.

        Newton steps on ``H = J^T J + S``, starting with the ``S`` given, that
        of a nearby root or 0.  Each pass does one of five things:

        1. While the cost can judge a step (:data:`ROW_NOISE`), it takes a
           trust-region step, which leaves a saddle along its negative
           curvature.  The step is tried straight and by :meth:`retract`, and
           the better one is taken if it lowers the cost.  ``S`` is measured
           when it no longer predicts the decrease.
        2. A step's decrease is second order in its size, so it drowns in the
           cost's noise well before the root, where the gradient still resolves
           the step.  A step shorter than :data:`S_RANGE` that does not lower
           the cost shows that the noise is larger than assumed, and raises it.
           From there on it needs ``S`` measured nearby (:data:`S_RANGE`), and
           measures it if it is not.
        3. It gives up where ``H`` is not positive, since a Newton step does not
           lead to a minimum there.
        4. It stops, converged, if the next full Newton step is negligible
           (:data:`STEP_TOL`).
        5. Otherwise it takes that step.

        Returns ``converged``, ``stop`` (why it ended), ``nfev``, ``njev``, the
        :meth:`linearize` ``point`` it ended at and its ``S``.
        """
        point, nfev, njev = self.linearize(b, x), 1, 1
        converged, stop = False, f"did not converge in {self.config.max_steps} steps (max_steps)"
        radius, noise = RADIUS, ROW_NOISE
        last_size = np.inf  # the last full Newton step with this S
        S_age, S_distance = 0, np.inf  # passes and distance since S was measured
        for step in range(int(self.config.max_steps)):
            curvature, U = np.linalg.eigh(self.scales[:, None] * (point.J.T @ point.J + S) * self.scales)
            curvature[np.abs(curvature) <= curvature.size * np.finfo(float).eps * np.abs(curvature).max()] = 0.0
            gradient = U.T @ (self.scales * point.gradient)
            if curvature[0] > 0.0:
                newton = -gradient / curvature
                size, newton_decrease = float(np.linalg.norm(newton)), -0.5 * float(gradient @ newton)
            else:  # no minimum to step to
                size, newton_decrease = np.inf, 0.0
            c, decrease = _trust_region_step(curvature, gradient, radius)
            length = float(np.linalg.norm(c))
            S_age += 1
            if verbose:
                print(f"[three_terms] {step:3d}: cost {point.cost:.6e}, full Newton step {size:.1e}, "
                      f"trust region {radius:.1e}, {S_distance:.1e} from the last measured S")
            # the noise of the rows that would hide this step's decrease
            hidden_by = max(newton_decrease, decrease) / np.sqrt(2.0 * point.cost) if point.cost > 0.0 else 0.0
            if hidden_by > noise:  # 1. a trust-region step
                p = self.scales * (U @ c)
                trials = [point.b + p, self.retract(point.b, p)]
                costs = [self.cost(trial, x) for trial in trials]
                nfev += 2
                best = int(np.argmin(costs))
                ratio = (point.cost - costs[best]) / decrease
                taken = ratio >= ACCEPT
                if taken:
                    point = self.linearize(trials[best], x)
                    njev += 1
                    S_distance += length
                outdated = np.isfinite(ratio) and abs(ratio - 1.0) > MODEL_ERROR and S_distance > 0.0
                if outdated and S_age >= S_PASSES:
                    S = self.measure_curvature(point, x)
                    S_age, S_distance, last_size = 0, 0.0, np.inf
                elif not taken:
                    radius = 0.25 * length
                    if length <= S_RANGE and np.isfinite(costs[best]):
                        noise = hidden_by
                    elif radius < STEP_TOL:
                        stop = "did not converge: no step from its last boundary lowers the cost"
                        break
                if ratio > 0.75 and length > 0.99 * radius:
                    radius *= 2.0
            elif S_distance > S_RANGE:  # 2. measure S
                S = self.measure_curvature(point, x)
                S_age, S_distance, last_size = 0, 0.0, np.inf
            elif curvature[0] <= 0.0:  # 3. give up
                stop = "did not converge: its last boundary is not a minimum of the cost"
                break
            elif size <= STEP_TOL or 0.5 * last_size < size <= S_RANGE:  # 4. stop
                converged, stop = True, "converged"
                break
            else:  # 5. a full Newton step
                point = self.linearize(point.b + self.scales * (U @ newton), x)
                nfev, njev = nfev + 1, njev + 1
                S_distance += size
                last_size = size
        return SimpleNamespace(converged=converged, stop=stop, nfev=nfev, njev=njev, point=point, S=S)

    def result(self, fit, x) -> ThreeTermsResult:
        """The :class:`ThreeTermsResult` of a :meth:`root` fit in the field of ``x``."""
        b = fit.point.b
        eq = self.problem.equilibrium_from_x(b)
        residuals = self.interface(fit.point.q).report(self.field_from_parameters(x))
        message = (f"The three-term fit {fit.stop}. Interface residuals: B.n {residuals.normal:.2e}, "
                   f"pressure {residuals.pressure:.2e}, sheet current {residuals.sheet_current:.2e}.")
        return ThreeTermsResult(residuals=residuals, converged=fit.converged, message=message,
                                cost=fit.point.cost, nfev=fit.nfev, njev=fit.njev,
                                input=self.problem.input_from_x(b), equilibrium=eq)


def _starting_equilibrium(inp: VmecInput, initial_boundary: VmecInput | None):
    """``(deck, equilibrium)``: the fixed-boundary deck of the trials, on ``inp``'s last grid with the interior's
    modes, and the equilibrium of the start's boundary, solved on ``inp``'s ladder, that the trials restart from."""
    from .errors import VmecConvergenceError
    from .optimize import solve_equilibrium

    if bool(inp.lasym):
        raise NotImplementedError("the three-term free boundary supports lasym = False only")
    if bool(inp.lposition_control):
        raise NotImplementedError("the three-term free boundary has no position control: it finds the plasma's "
                                  "position in the field as given; set LPOSITION_CONTROL = F")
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
    first = solve_equilibrium(deck)
    if not bool(first.result.converged):
        raise VmecConvergenceError("the initial boundary has no converged fixed-boundary equilibrium")
    last = {name: np.atleast_1d(np.asarray(getattr(deck, name)))[-1:]
            for name in ("ns_array", "ftol_array", "niter_array")}
    return replace(deck, **last), first


def _boundary_points(deck: VmecInput, max_mode):
    """``points(b, shift)``: ``(R, Z)`` of the boundary ``b`` on a grid of one field period, at the poloidal angles
    ``theta + shift``."""
    from .optimize import boundary_arrays_from_x

    n_theta, n_phi = 8 * int(deck.mpol) + 8, 8 * int(deck.ntor) + 8
    phi, theta = np.meshgrid(2.0 * np.pi * np.arange(n_phi) / (n_phi * int(deck.nfp)),
                             2.0 * np.pi * np.arange(n_theta) / n_theta, indexing="ij")
    phi, theta = jnp.asarray(phi.ravel()), jnp.asarray(theta.ravel())

    def points(b, shift):
        rc, zs = boundary_arrays_from_x(deck, b, max_mode, vary_major_radius=True)[:2]
        m, n = jnp.arange(rc.shape[1]), (jnp.arange(rc.shape[0]) - (rc.shape[0] - 1) // 2) * int(deck.nfp)
        angle = m * (theta + shift)[:, None, None] - n[:, None] * phi[:, None, None]
        return jnp.stack([jnp.sum(rc * jnp.cos(angle), axis=(1, 2)), jnp.sum(zs * jnp.sin(angle), axis=(1, 2))])

    return points


def _trust_region_step(curvature, gradient, radius):
    """``(c, decrease)``: the minimizer ``c`` of ``gradient . c + c . diag(curvature) . c / 2`` with
    ``|c| <= radius``, in the Hessian's eigenbasis (``curvature`` ascending), and the decrease it predicts (Moré and
    Sorensen 1983: the shift ``mu`` of ``c = -gradient / (curvature + mu)`` found by bisection).  With a negative
    curvature it always reaches ``radius``, along the lowest one if the gradient has no part there (their hard case).
    The decrease is a sum of terms that are not negative, and 0 only if ``c`` is."""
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
    if curvature[0] < 0.0:
        c[0] = np.copysign(np.sqrt(max(radius**2 - c[1:] @ c[1:], 0.0)), c[0])
    return c, float(np.sum(c**2 * (0.5 * curvature + shift)))


def _on_ladder(inp: VmecInput, config: ThreeTermsConfig, *, ns_array, ftol_array, niter_array, raise_unconverged,
               position_control, deck_only, **solve_kwargs):
    """``three_terms=`` of the free-boundary solvers: the fit on their ladder, returned as the fitted boundary's
    :class:`~vmex.core.solver.SolveResult` with ``three_terms`` set.  A fit that did not converge raises, or with
    ``raise_unconverged`` false has ``converged`` False and VMEC's ``more_iter_flag``, whatever its interior's.
    ``deck_only`` holds the arguments that must be ``None``, since the fit takes them from the deck."""
    from .errors import MORE_ITER_FLAG, VmecConvergenceError
    from .position_control import resolve_position_control

    passed = [name for name, value in deck_only.items() if value is not None]
    if passed:
        raise NotImplementedError(f"three_terms takes {' and '.join(passed)} from the deck; set it on inp instead of "
                                  "passing it")
    ladder = replace(inp, lposition_control=resolve_position_control(position_control, inp) is not None,
                     ns_array=np.asarray(inp.ns_array if ns_array is None else ns_array),
                     ftol_array=np.asarray(inp.ftol_array if ftol_array is None else ftol_array),
                     niter_array=np.asarray(inp.niter_array if niter_array is None else niter_array))
    fit = solve_free_boundary_three_terms(ladder, config, **solve_kwargs)
    if raise_unconverged and not fit.converged:
        raise VmecConvergenceError(fit.message, hint="raise ThreeTermsConfig.max_steps or start from a closer boundary")
    status = {} if fit.converged else dict(converged=False, ier_flag=MORE_ITER_FLAG)
    return replace(fit.equilibrium.result, three_terms=fit, **status)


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
