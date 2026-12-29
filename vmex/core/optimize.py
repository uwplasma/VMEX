"""Optimization objectives and least-squares driver for the new core (§5.1, §10).

Simsopt-style vocabulary for the QA/QH/QP/QI examples on the pure new core:

- :class:`QuasisymmetryRatioResidual`, the two-term quasisymmetry ratio
  residual of Landreman & Paul (simsopt convention), evaluated from the
  wout-engine field tables of a converged core state.
- practical scalar targets, :func:`aspect_ratio`, :func:`mean_iota`,
  :func:`edge_iota`, :func:`mirror_ratio`, :func:`volume`,
  :func:`magnetic_well`, :func:`max_elongation`, each a pure function of
  ``(SpectralState, SolverRuntime)``.
- :func:`quasi_isodynamic_residual`, the Goodman-style QI residual of
  :mod:`vmex.core.qi`, re-exported here.
- :func:`least_squares`, a thin :func:`scipy.optimize.least_squares` driver
  over boundary Fourier dofs (:func:`pack_boundary`/:func:`unpack_boundary`),
  taking weighted ``(callable, target, weight)`` terms.
- :func:`minimize`, the same residual definition scalarized as
  ``0.5 * sum(residual**2)`` and minimized with L-BFGS-B, so one reverse
  implicit adjoint supplies the gradient without a dense residual Jacobian.

Helicity conventions (as in simsopt)
------------------------------------
The QS residual keeps the ``|B|`` spectrum aligned with the single helicity
``chi = helicity_m * theta - helicity_n * nfp * phi``. ``helicity_n`` is in
units of ``nfp`` (the internal target mode number is ``nn = helicity_n * nfp``):

- QA: ``(helicity_m, helicity_n) = (1, 0)``
- QH: ``(1, -1)`` (i.e. ``chi = theta + nfp*phi``, the simsopt sign, the
  usual "``n = -nfp``" written in physical toroidal mode numbers)
- QP: ``(0, 1)``

Gradient modes
--------------
:func:`least_squares` defaults to scipy finite differences (``jac=None`` ->
``"2-point"``).  ``jac="implicit"`` uses :mod:`vmex.core.implicit`: each
trial boundary is solved once through
:func:`~vmex.core.implicit.solve_implicit` (a ``jax.custom_vjp`` around the
host solver) and the exact residual Jacobian comes from *forward* implicit
differentiation of the fixed point, one preconditioned GMRES per boundary
dof instead of one full equilibrium solve per dof (warm cost ~1.5 hot
equilibrium solves independent of the dof count, vs one hot solve per dof
for 2-point FD).  In implicit mode every objective term must be a traceable
function of ``(SpectralState, SolverRuntime)``; terms exposing a
``residuals_state`` method (:class:`QuasisymmetryRatioResidual`) contribute
their full pointwise residual vector (Gauss-Newton geometry, internal-grid
sampling instead of the wout grid).  Wout-engine terms (:func:`d_merc`,
:func:`l_grad_b`, the Boozer-based QI residual) run on host NumPy and are
finite-difference-only; under ``jac="implicit"`` use :func:`d_merc_state` /
:func:`mercier_stability_residual`, :func:`jdotb_residual`, and
:func:`l_grad_b_state` instead.  The implicit parameter map supports lasym
via the four RBC/ZBS/RBS/ZBC boundary families and a traceable ``readin.f``
delta rotation (FD-validated); the traceable QS-ratio term follows, using the
stored full poloidal grid for ``lasym`` states instead of mirroring VMEC's
reduced ``[0, pi]`` grid.
"""

from __future__ import annotations

import collections
import concurrent.futures
import dataclasses
import functools
import inspect
from dataclasses import dataclass
from functools import cached_property
from threading import RLock
from typing import Any, Callable, Iterable, Sequence

import numpy as np

import jax
import jax.numpy as jnp

from solvax import (
    auto_chunk_size,
    chunk_map,
)

from .device import AUTO, out_of_memory
from .errors import (
    AdjointSolveError, VmecConvergenceError, VmecInputError,
    notice_once,
)
from .input import VmecInput
from .multigrid import solve_multigrid
from .postprocess import flux_nodes
from .solver import (
    SolveResult,
    SolverRuntime,
    SpectralState,
    evaluate_forces,
    prepare_runtime,
    resolution_from_input,
)
from .stability import (
    ballooning_growth_rate,
    ballooning_residual,
    d_merc_state,
    glasser_d_r_state,
    glasser_stability_residual,
    jdotb_residual,
    jdotb_state,
    mercier_shear_state,
    mercier_stability_residual,
    trial_pressure_d_merc_state,
    trial_pressure_glasser_d_r_state,
    trial_pressure_mercier_stability_residual,
    trial_pressure_glasser_stability_residual,
)

# Shared state-physics primitives (statephysics.py, R26a).  Re-exported here
# for backward compatibility: external user code and tests reach them as
# ``vmex.core.optimize._as_1d`` etc.
from .statephysics import (
    _as_1d,
    _field_chain,
    _full_surface_values,
    _hard_max,
    _hard_min,
    _half_grid,
    _interp_half_grid,
    _half_mesh_profiles,
    _lgradb_grid,
    _lgradb_state_tables,
    _mode_matrix,
    aspect_ratio,
    edge_iota,
    elongation_profile,
    iota_edge,
    max_elongation,
    min_boundary_curvature_radius,
    mean_iota,
    min_abs_iota,
    max_abs_iota,
    edge_jacobian_ratio,
    axis_excursion,
    soft_min_abs_iota,
    volume,
    volume_average_beta,
)
from .wout import WoutData, wout_from_state
from .problem import Evaluation, FunctionProblem, VmecProblem, _run_with_progress
from .monitoring import EquilibriumReporter, OptimizationMonitor, OptimizationRecord, StallStop, scipy_least_squares

__all__ = [
    "report_targets",
    "VmecProblem",
    "FunctionProblem",
    "Evaluation",
    "EquilibriumReporter",
    "OptimizationMonitor",
    "OptimizationRecord",
    "StallStop",
    "scipy_least_squares",
    "make_problem",
    "Equilibrium",
    "solve_equilibrium",
    "QuasisymmetryRatioResidual",
    "aspect_ratio",
    "mean_iota",
    "min_abs_iota",
    "max_abs_iota",
    "edge_jacobian_ratio",
    "axis_excursion",
    "Band",
    "at_least",
    "at_most",
    "between",
    "stability_terms",
    "soft_min_abs_iota",
    "edge_iota",
    "iota_edge",
    "mirror_ratio",
    "volume",
    "volume_average_beta",
    "magnetic_well",
    "weighted_magnetic_well",
    "elongation_profile",
    "max_elongation",
    "min_boundary_curvature_radius",
    "d_merc",
    "d_merc_state",
    "mercier_stability_residual",
    "jdotb_state",
    "jdotb_residual",
    "mercier_shear_state",
    "glasser_d_r_state",
    "glasser_stability_residual",
    "ballooning_residual",
    "ballooning_growth_rate",
    "trial_pressure_d_merc_state",
    "trial_pressure_glasser_d_r_state",
    "trial_pressure_mercier_stability_residual",
    "trial_pressure_glasser_stability_residual",
    "l_grad_b",
    "l_grad_b_state",
    "l_grad_b_excess_state",
    "boundary_dof_names",
    "boundary_arrays_from_x",
    "pack_boundary",
    "unpack_boundary",
    "residuals_from_tuples",
    "resample_current_profile",
    "least_squares",
    "minimize",
    "RedlBootstrapMismatch",  # noqa: F822 - provided lazily by __getattr__ below
    "BootstrapFiniteNuResidual",  # noqa: F822 - provided lazily by __getattr__ below
    "quasi_isodynamic_residual",  # noqa: F822 - provided lazily by __getattr__ below
    "boozer_modes_from_wout",  # noqa: F822 - provided lazily by __getattr__ below
    "quasi_isodynamic_residual_from_wout",  # noqa: F822 - provided lazily by __getattr__ below
    "GammaAlpha",  # noqa: F822 - provided lazily by __getattr__ below
    "GammaC",  # noqa: F822 - provided lazily by __getattr__ below
    "fast_ion_from_state",  # noqa: F822 - provided lazily by __getattr__ below
]

Array = Any


def __getattr__(name: str):  # PEP 562 lazy re-export
    # bootstrap.py lazily imports this module inside self_consistent_bootstrap,
    # so the f_boot objective is re-exported lazily to keep the two decoupled.
    if name in ("RedlBootstrapMismatch", "BootstrapFiniteNuResidual"):
        from . import bootstrap
        return getattr(bootstrap, name)
    # fastion.py needs the optional NEO_JAX; the lazy re-export keeps the
    # fast-ion proxies import-light like the f_boot term.
    if name in ("GammaAlpha", "GammaC", "fast_ion_from_state"):
        from . import fastion
        return getattr(fastion, name)
    if name in ("quasi_isodynamic_residual", "boozer_modes_from_wout",
                "quasi_isodynamic_residual_from_wout"):
        from . import qi
        return getattr(qi, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ===========================================================================
# Converged-equilibrium bundle
# ===========================================================================


@dataclass(frozen=True)
class Equilibrium:
    """A converged fixed-boundary equilibrium plus its evaluation contexts.

    Objective callables in :func:`least_squares` receive one of these.  The
    ``solution`` and ``solver_context`` are the clear public names for the
    solver-native ``state`` and ``runtime`` attributes. They feed the
    differentiable scalar targets; ``wout`` (built lazily, host NumPy) feeds
    wout-table objectives (QS ratio residual, Boozer-based QI residual).
    """

    inp: VmecInput
    state: SpectralState
    runtime: SolverRuntime
    result: SolveResult
    field_factory: Callable[[], Any] | None = dataclasses.field(
        default=None, repr=False, compare=False)
    exterior_field_factory: Callable[..., Any] | None = dataclasses.field(
        default=None, repr=False, compare=False)

    @property
    def solution(self) -> SpectralState:
        """Converged spectral equilibrium coefficients and force arrays."""
        return self.state

    @property
    def solver_context(self) -> SolverRuntime:
        """Read-only grids, profiles, and constants used to evaluate the solution."""
        return self.runtime

    @cached_property
    def wout(self) -> WoutData:
        """Full wout dataset of this state (``vmex.core.wout``, cached)."""
        r = self.result
        return wout_from_state(
            inp=self.inp, state=self.state, lconm1=self.runtime.setup.lconm1,
            fsqr=float(r.fsqr), fsqz=float(r.fsqz), fsql=float(r.fsql),
            niter=int(r.iterations), converged=bool(r.converged),
        )

    def exterior_field(self, **kwargs):
        """Return a field that can be queried outside the plasma surface."""
        if self.exterior_field_factory is not None:
            return self.exterior_field_factory(**kwargs)
        from .extender import VmecExtender

        return VmecExtender.from_equilibrium(self, **kwargs)

    @cached_property
    def field(self):
        """Pointwise magnetic field inside the plasma boundary."""
        if self.field_factory is not None:
            return self.field_factory()
        from .extender import VmecInteriorField

        return VmecInteriorField.from_state(
            self.inp, self.state, runtime=self.runtime)

    def set_points(self, points: Array) -> "Equilibrium":
        """Store Cartesian points for pointwise field evaluation."""
        self.field.set_points(points)
        return self

    def set_points_xyz(self, points: Array) -> "Equilibrium":
        """Store Cartesian ``(x, y, z)`` points for field evaluation."""
        self.field.set_points_xyz(points)
        return self

    def set_points_cyl(self, points: Array) -> "Equilibrium":
        """Store cylindrical ``(R, phi, Z)`` points for field evaluation."""
        self.field.set_points_cyl(points)
        return self

    def set_points_flux(self, points: Array) -> "Equilibrium":
        """Store VMEC ``(s, theta, phi)`` points inside the plasma."""
        self.field.set_points_flux(points)
        return self

    def field_in_flux_coordinates(self):
        """Return the interior field in the ``(s, theta, phi)`` basis."""
        return self.field.field_in_flux_coordinates()

    def B(self, points: Array | None = None) -> Array:
        """Return Cartesian ``B`` inside the plasma."""
        return self.field.B(points)

    def absB(self, points: Array | None = None) -> Array:
        """Return ``|B|`` inside the plasma."""
        return self.field.absB(points)

    def gradB(self, points: Array | None = None) -> Array:
        """Return the Cartesian field gradient inside the plasma."""
        return self.field.gradB(points)

    def gradgradB(self, points: Array | None = None) -> Array:
        """Return the second Cartesian derivative of ``B``."""
        return self.field.gradgradB(points)

    def gradgradgradB(self, points: Array | None = None) -> Array:
        """Return the third Cartesian derivative of ``B``."""
        return self.field.gradgradgradB(points)

    def B_vjp(self, vector: Array) -> Array:
        """Return the VJP of :meth:`B` in the originating problem's DOFs."""
        return self.field.B_vjp(vector)

    def gradB_vjp(self, vector: Array) -> Array:
        """Return the VJP of :meth:`gradB` in the problem's DOFs."""
        return self.field.gradB_vjp(vector)

    def gradgradB_vjp(self, vector: Array) -> Array:
        """Return the VJP of :meth:`gradgradB` in the problem's DOFs."""
        return self.field.gradgradB_vjp(vector)

    def gradgradgradB_vjp(self, vector: Array) -> Array:
        """Return the VJP of :meth:`gradgradgradB` in the problem's DOFs."""
        return self.field.gradgradgradB_vjp(vector)


def _auto_jac_chunk(dim: int) -> int:
    """Avoid a second remainder graph without expanding the memory budget."""
    bound = min(int(auto_chunk_size(dim)), int(np.ceil(np.sqrt(dim))))
    # lax.map traces a separate vmap for the tail. Prefer a nearby divisor,
    # but retain the original width when avoiding a tail would serialize it.
    widths = range(bound, (bound + 1) // 2 - 1, -1)
    return next((width for width in widths if dim % width == 0), bound)


def _linear_response_summary(report: Any) -> jnp.ndarray:
    """Return ``[iterations, failed columns, residual, tolerance, total, columns]``.

    ``iterations`` is the largest per-column Krylov count and ``total`` their
    sum over the ``columns`` solves.
    """
    iterations = jnp.asarray(getattr(report, "iterations", 0)).ravel()
    converged = jnp.asarray(getattr(report, "converged", True)).ravel()
    residual = jnp.asarray(getattr(report, "residual_norm", 0.0)).ravel()
    tolerance = jnp.asarray(getattr(report, "tolerance", jnp.inf)).ravel()
    relative = residual / jnp.maximum(tolerance, jnp.finfo(residual.dtype).tiny)
    worst = jnp.argmax(relative)
    return jnp.stack((
        jnp.max(iterations).astype(jnp.float64),
        jnp.sum(jnp.logical_not(converged)).astype(jnp.float64),
        residual[worst].astype(jnp.float64),
        tolerance[worst].astype(jnp.float64),
        jnp.sum(iterations).astype(jnp.float64),
        jnp.asarray(iterations.size, dtype=jnp.float64),
    ))


def _record_linear_response(holder: dict, summary: Any, cfg: Any = None) -> None:
    """Record the implicit Jacobian's solver effort."""
    values = np.asarray(jax.device_get(summary), dtype=float).ravel()
    if cfg is not None and values.size >= 6 and np.all(np.isfinite(values[4:6])):
        from . import implicit as imp

        imp._count(cfg, jacobians=1, jacobian_columns=int(values[5]),
                   jacobian_krylov_iterations=int(values[4]))
    if values.size < 2 or not np.all(np.isfinite(values)):
        return
    iterations, unconverged = int(values[0]), int(values[1])
    holder["jac_certifier_iterations"] = iterations
    holder["jac_certifier_unconverged"] = unconverged
    holder["jac_certifier_worst"] = max(
        int(holder.get("jac_certifier_worst", 0)), iterations)


def _jacobian_layout(blocks, params, state, solver):
    """Row counts and whether a forward Jacobian needs the reverse adjoint."""
    def has_custom_vjp(graph):
        # Repeated jit calls can share a subgraph. Visit each just once.
        graph = getattr(graph, "jaxpr", graph)
        if id(graph) in seen:
            return False
        seen.add(id(graph))
        for eqn in graph.eqns:
            if eqn.primitive.name.startswith("custom_vjp"):
                return True
            for child in jax.tree.leaves(eqn.params):
                if (hasattr(child, "eqns") or hasattr(child, "jaxpr")) and has_custom_vjp(child):
                    return True
        return False

    graph, shapes = jax.make_jaxpr(blocks, return_shape=True)(params, state)
    sizes = [int(np.prod(block.shape)) for block in shapes]
    seen = set()
    if solver == "reverse" or not has_custom_vjp(graph):
        return sizes, False

    # Lower without executing. A custom VJP behind stop_gradient needs
    # no tangent, and a nested jit can defer a missing JVP to lowering.
    def tangent(p, z, dp, dz):
        return jax.jvp(blocks, (p, z), (dp, dz))[1]

    try:
        jax.jit(tangent).lower(params, state, params, state)
    except TypeError as exc:
        if "forward-mode autodiff (jvp) to a custom_vjp" not in str(exc):
            raise
        return sizes, True
    return sizes, False


def _select_host_jacobian(
    candidate: np.ndarray,
    summary: Any,
    *,
    jac_solver: str,
    reverse_candidate: Callable[[], np.ndarray],
) -> tuple[np.ndarray, bool]:
    """Accept a certified host Jacobian, retry ``auto``, or raise."""
    evidence = np.asarray(jax.device_get(summary), dtype=float).ravel()
    if evidence.size < 4 or not np.all(np.isfinite(evidence)):
        raise FloatingPointError("invalid implicit-Jacobian certificate")
    iterations, failed, residual, tolerance = evidence[:4]
    failed = int(failed)
    finite = np.all(np.isfinite(candidate))
    if failed == 0 and finite:
        return candidate, False
    if jac_solver != "auto":
        reason = (f"left {failed} columns uncertified" if failed else
                  "returned non-finite values")
        raise AdjointSolveError(
            message=f"implicit Jacobian {jac_solver!r} lane {reason}",
            hint=(
                "use implicit_jacobian_method='auto' for an independently "
                "certified reverse fallback, or increase the Jacobian "
                "Krylov budget"
            ),
            iterations=int(iterations),
            residual_norm=float(residual),
            tolerance=float(tolerance),
        )
    notice_once("jacobian-reverse-retry", (
        f"{failed} implicit-Jacobian columns missed tolerance {tolerance:g} after {int(iterations)} "
        "Krylov iterations; the automatic method recomputes this Jacobian with the reverse adjoint"
        if failed else "the implicit Jacobian was not finite; the automatic method recomputes it "
        "with the reverse adjoint"))
    return reverse_candidate(), True


def _select_jax_jacobian(
    candidate: jnp.ndarray,
    summary: jnp.ndarray,
    reverse_candidate: Callable[[], jnp.ndarray],
) -> jnp.ndarray:
    """Accept a certified JAX Jacobian or run the jittable reverse fallback."""
    certified = (
        jnp.all(jnp.isfinite(summary))
        & (summary[1] == 0)
        & jnp.all(jnp.isfinite(candidate))
    )
    return jax.lax.cond(
        certified,
        lambda _: candidate,
        lambda _: reverse_candidate(),
        operand=None,
    )


def solve_equilibrium(
    inp: VmecInput,
    *,
    initial_state: SpectralState | None = None,
    raise_on_max_iterations: bool = False,
    verbose: bool = False,
    forward_ftol: float | None = None,
    forward_max_iterations: int | None = None,
    polish_force_balance: bool | str = False,
    **solve_kwargs,
) -> Equilibrium:
    """Converge ``inp`` with the core multigrid solver -> :class:`Equilibrium`.

    ``verbose=True`` prints the VMEC iteration table, including the current
    iteration count and force residuals.  ``raise_on_max_iterations=False``
    by default: during optimization a
    NITER-exhausted trial state is still a usable (penalized) sample.
    VMEC2000 behaves the same way.  Extra keywords go to
    :func:`vmex.core.multigrid.solve_multigrid`. ``forward_ftol`` and
    ``forward_max_iterations`` replace the input ladder's final tolerance and
    iteration cap, using the same names as the optimization problem API.
    Force-balance polishing is strictly opt-in: the default
    ``polish_force_balance=False`` returns the ordinary converged VMEC state.
    ``hold_m1=True`` (a :func:`~vmex.core.multigrid.solve_multigrid` keyword)
    holds the m=1 constrained coordinate on the initial guess, as the
    implicit lanes do; the default releases it as VMEC2000 does.

    Returns an :class:`Equilibrium` holding ``inp``, the final (or polished)
    state, the runtime at the final ``ns`` and the solve result; its
    ``wout`` attribute gives the VMEC2000 output tables in SI units.
    """
    if inp.lfreeb:
        raise VmecInputError("LFREEB = T: solve_equilibrium needs a fixed-boundary input", hint=(
            "solve_equilibrium builds a fixed-boundary optimisation equilibrium but the input "
            "has LFREEB = T; use vmex.solve_free_boundary_multigrid (or the single-stage "
            "free-boundary optimisation), or pass dataclasses.replace(inp, lfreeb=False)"))
    if forward_ftol is not None and "ftol_array" in solve_kwargs:
        raise ValueError("forward_ftol and ftol_array cannot both be supplied")
    if forward_max_iterations is not None and "niter_array" in solve_kwargs:
        raise ValueError(
            "forward_max_iterations and niter_array cannot both be supplied"
        )
    inp = _with_forward_controls(inp, forward_ftol, forward_max_iterations)
    result = solve_multigrid(
        inp, verbose=verbose, initial_state=initial_state,
        raise_on_max_iterations=raise_on_max_iterations,
        polish_force_balance=polish_force_balance, **solve_kwargs,
    )
    state = (
        result.polished_state
        if result.polished_state is not None
        else result.state
    )
    ns = int(np.shape(state.R_cos)[0])
    runtime = prepare_runtime(inp, resolution_from_input(inp, ns=ns))
    return Equilibrium(inp=inp, state=state, runtime=runtime, result=result)


# ===========================================================================
# Quasisymmetry ratio residual (simsopt convention)
# ===========================================================================


class QuasisymmetryRatioResidual:
    """Two-term quasisymmetry ratio residual (simsopt convention).

    On each requested surface the field is sampled on a uniform
    ``(theta, phi)`` grid (VMEC angles) and the pointwise residual

    ``f = [(B x grad B . grad psi)(nn - iota*m) - (B . grad B)(m*G + nn*I)] / B^3``

    (``m = helicity_m``, ``nn = helicity_n * nfp``, ``G``/``I`` the Boozer
    covariant field averages ``bvco``/``buco``, ``psi`` the toroidal flux over
    ``2 pi``) is multiplied by ``sqrt(w_j * nfp*dtheta*dphi*|sqrt g| / V')``
    so that ``total = sum(residuals**2) = sum_j w_j <f^2>_j``, simsopt's
    surface-averaged QS ratio (Landreman & Paul, Phys. Rev. Lett. 128,
    035001, 2022).  ``f`` vanishes identically iff ``|B|`` depends on the
    Boozer angles only through ``helicity_m*theta_B - nn*phi_B``.

    ``surfaces`` are VMEC mesh coordinates (normalized toroidal flux for
    identity APHI). The signed derivative ``phips`` and fields are interpolated
    on the half mesh; ``weights`` ``w_j`` default to 1.  The grid is
    ``ntheta x nphi`` (default 63 x 64) uniform VMEC angles over one field
    period.

    The evaluation consumes the parity-proven wout-engine tables
    (``bmnc/gmnc/bsub*/bsup*``, :mod:`vmex.core.nyquist`) of a
    :class:`~vmex.core.wout.WoutData`, from
    :func:`~vmex.core.wout.wout_from_state` or any ``wout_*.nc``.
    """

    name = "qs"

    def __init__(
        self,
        surfaces,
        helicity_m: int = 1,
        helicity_n: int = 0,
        *,
        weights: Iterable[float] | None = None,
        ntheta: int = 63,
        nphi: int = 64,
    ):
        self.surfaces = np.atleast_1d(np.asarray(surfaces, dtype=float))
        self.helicity_m = int(helicity_m)
        self.helicity_n = int(helicity_n)
        self.weights = None if weights is None else np.asarray(list(weights), dtype=float)
        self.ntheta = int(ntheta)
        self.nphi = int(nphi)

    # -- wout-table evaluation ------------------------------------------------

    def compute(self, wout) -> dict[str, Array]:
        """Full diagnostics dict from a wout-like object or :class:`Equilibrium`."""
        if isinstance(wout, Equilibrium):
            wout = wout.wout
        surfaces = _as_1d(self.surfaces)
        nsurf = int(surfaces.shape[0])
        weights = jnp.ones((nsurf,)) if self.weights is None else _as_1d(self.weights)
        if int(weights.shape[0]) != nsurf:
            raise ValueError("weights must have the same length as surfaces")

        nfp = int(wout.nfp)
        iotas = _as_1d(np.asarray(wout.iotas, dtype=float))
        ns = int(iotas.shape[0])
        xm = _as_1d(np.asarray(wout.xm_nyq, dtype=float))
        xn = _as_1d(np.asarray(wout.xn_nyq, dtype=float))
        mn = int(xm.shape[0])
        s_half = _half_grid(ns, iotas.dtype)

        def half(values):
            return _interp_half_grid(values[1:], surfaces, s_half)

        iota = half(iotas)
        G = half(_as_1d(np.asarray(wout.bvco, dtype=float)))
        I = half(_as_1d(np.asarray(wout.buco, dtype=float)))  # noqa: E741 - Boozer I

        tables = {}
        for name in ("gmnc", "bmnc", "bsubumnc", "bsubvmnc", "bsupumnc", "bsupvmnc"):
            tables[name] = half(_mode_matrix(wout, name, ns=ns, mn=mn))
        lasym = bool(getattr(wout, "lasym", False))
        for name in ("gmns", "bmns", "bsubumns", "bsubvmns", "bsupumns", "bsupvmns"):
            tables[name] = half(_mode_matrix(wout, name, ns=ns, mn=mn, optional=True)
                                if lasym else jnp.zeros((ns, mn)))

        theta1d = jnp.linspace(0.0, 2.0 * jnp.pi, self.ntheta, endpoint=False)
        phi1d = jnp.linspace(0.0, 2.0 * jnp.pi / nfp, self.nphi, endpoint=False)
        dtheta, dphi = theta1d[1] - theta1d[0], phi1d[1] - phi1d[0]
        angle = (theta1d[:, None, None] * xm[None, None, :]
                 - phi1d[None, :, None] * xn[None, None, :])
        cosangle, sinangle = jnp.cos(angle), jnp.sin(angle)

        def synth(cos_tab, sin_tab, cos_w=cosangle, sin_w=sinangle):
            return (jnp.einsum("sm,tpm->stp", cos_tab, cos_w)
                    + jnp.einsum("sm,tpm->stp", sin_tab, sin_w))

        modB = synth(tables["bmnc"], tables["bmns"])
        dB_dtheta = (jnp.einsum("sm,tpm,m->stp", tables["bmnc"], -sinangle, xm)
                     + jnp.einsum("sm,tpm,m->stp", tables["bmns"], cosangle, xm))
        dB_dphi = (jnp.einsum("sm,tpm,m->stp", tables["bmnc"], sinangle, xn)
                   + jnp.einsum("sm,tpm,m->stp", tables["bmns"], -cosangle, xn))
        sqrtg = synth(tables["gmnc"], tables["gmns"])
        bsubu = synth(tables["bsubumnc"], tables["bsubumns"])
        bsubv = synth(tables["bsubvmnc"], tables["bsubvmns"])
        bsupu = synth(tables["bsupumnc"], tables["bsupumns"])
        bsupv = synth(tables["bsupvmnc"], tables["bsupvmns"])

        d_psi_d_s = half(_as_1d(np.asarray(wout.phips, dtype=float)))[:, None, None]
        sqrtg_safe = jnp.where(sqrtg != 0.0, sqrtg, jnp.ones_like(sqrtg))
        B_dot_grad_B = bsupu * dB_dtheta + bsupv * dB_dphi
        B_cross_grad_B_dot_grad_psi = (
            d_psi_d_s * (bsubu * dB_dphi - bsubv * dB_dtheta) / sqrtg_safe)

        tiny = jnp.asarray(jnp.finfo(sqrtg.dtype).tiny, dtype=sqrtg.dtype)
        sqrtg_abs = jnp.maximum(jnp.abs(sqrtg), tiny)
        modB_safe = jnp.maximum(jnp.abs(modB), tiny)
        V_prime = nfp * dtheta * dphi * jnp.sum(sqrtg_abs, axis=(1, 2))

        nn = self.helicity_n * nfp
        prefactor = jnp.sqrt(
            weights[:, None, None] * nfp * dtheta * dphi / V_prime[:, None, None] * sqrtg_abs)
        residuals3d = prefactor * (
            B_cross_grad_B_dot_grad_psi * (nn - iota[:, None, None] * self.helicity_m)
            - B_dot_grad_B * (self.helicity_m * G[:, None, None] + nn * I[:, None, None])
        ) / (modB_safe ** 3)

        residuals1d = jnp.ravel(residuals3d)
        return {
            "surfaces": surfaces,
            "residuals1d": residuals1d,
            "residuals3d": residuals3d,
            "profile": jnp.sum(residuals3d * residuals3d, axis=(1, 2)),
            "total": jnp.sum(residuals1d * residuals1d),
            "modB": modB,
            "iota": iota,
            "G": G,
            "I": I,
            "V_prime": V_prime,
        }

    def residuals(self, wout) -> jnp.ndarray:
        """Flat least-squares residual vector (target 0, weight applied by the driver)."""
        return self.compute(wout)["residuals1d"]

    def profile(self, wout) -> jnp.ndarray:
        """Per-surface sum of squared residuals."""
        return self.compute(wout)["profile"]

    def total(self, wout) -> Array:
        """Scalar QS ratio objective ``sum(residuals**2)``."""
        return self.compute(wout)["total"]

    def J(self, eq: Equilibrium) -> jnp.ndarray:
        """Objective-term entry point for :func:`least_squares` (residual vector)."""
        return self.residuals(eq)

    __call__ = J  # the instance itself can be an objective term

    # -- traceable (state, runtime) evaluation --------------------------------

    def _pointwise_state(self, state: SpectralState, rt: SolverRuntime):
        """Weighted pointwise QS residual on the solver's internal grid.

        Traceable core of the ``*_state`` methods.  The reduced ``[0, pi]``
        theta grid is mirrored to the full circle with the
        stellarator-symmetry map ``X(2 pi - theta, -zeta) = X(theta, zeta)``;
        ``|B|`` angular derivatives are FFT-spectral on that periodic grid.
        Returns ``(r3d, s_half)`` with ``r3d`` shaped
        ``(ns - 1, ntheta1, nzeta)`` normalized so ``sum_angles r3d[i]**2``
        is the surface-averaged QS ratio ``<f^2>`` of half-mesh surface
        ``i``, same quantity as the wout-table :meth:`profile`, agreeing at
        discretization level, not bitwise.  Symmetric runs mirror VMEC's
        reduced poloidal grid; ``lasym`` runs use the stored full grid.
        """
        setup = rt.setup
        s = jnp.asarray(setup.s_full)
        nfp = int(rt.resolution.nfp)
        _, jacobian, _, fields, _ = _field_chain(state, rt)

        # Half-mesh fields on the full theta circle, axis row dropped.
        lasym = bool(setup.lasym)

        def full(a):
            return _full_surface_values(a, lasym=lasym)

        # ``|B|`` on the half-mesh internal grid (bcovar.f: bsq = ``|B|``^2/2 + p).
        bsq2 = 2.0 * (jnp.asarray(fields.total_pressure)
                      - jnp.asarray(fields.pressure)[:, None, None])
        tiny = jnp.asarray(jnp.finfo(bsq2.dtype).tiny, dtype=bsq2.dtype)
        bmag = jnp.sqrt(jnp.maximum(full(bsq2), tiny))
        ntheta1, nzeta = int(bmag.shape[1]), int(bmag.shape[2])

        # FFT spectral differentiation on the full periodic (theta, zeta) grid;
        # zeta spans one field period, so d/dphi carries the nfp factor.
        kt = jnp.asarray(np.fft.fftfreq(ntheta1) * ntheta1)
        kz = jnp.asarray(np.fft.fftfreq(nzeta) * nzeta * nfp)
        bhat = jnp.fft.fft2(bmag, axes=(1, 2))
        dB_dtheta = jnp.real(jnp.fft.ifft2(1j * kt[None, :, None] * bhat, axes=(1, 2)))
        dB_dphi = jnp.real(jnp.fft.ifft2(1j * kz[None, None, :] * bhat, axes=(1, 2)))

        iota_h, G_h, I_h, _ = _half_mesh_profiles(rt, fields)
        d_psi_d_s = jnp.asarray(setup.phips)[1:, None, None]

        gsqrt = full(jacobian.sqrt_g)
        gsqrt_safe = jnp.where(gsqrt != 0.0, gsqrt, jnp.ones_like(gsqrt))
        B_dot_grad_B = full(fields.bsupu) * dB_dtheta + full(fields.bsupv) * dB_dphi
        B_cross_grad_B_dot_grad_psi = (
            d_psi_d_s * (full(fields.bsubu) * dB_dphi - full(fields.bsubv) * dB_dtheta)
            / gsqrt_safe)
        nn = self.helicity_n * nfp
        f = (B_cross_grad_B_dot_grad_psi * (nn - iota_h[:, None, None] * self.helicity_m)
             - B_dot_grad_B * (self.helicity_m * G_h + nn * I_h)[:, None, None]) / bmag ** 3

        # Flux-surface measure weights: sum_angles r3d^2 = <f^2> per surface.
        g_abs = jnp.abs(gsqrt)
        den = jnp.maximum(jnp.sum(g_abs, axis=(1, 2), keepdims=True), tiny)
        r3d = f * jnp.sqrt(g_abs / den)                # half-mesh js = 1..ns-1
        return r3d, 0.5 * (s[:-1] + s[1:])

    def _surface_coefficients(self, s_half: jnp.ndarray) -> jnp.ndarray:
        """Nonnegative half-mesh weights ``c`` with ``sum(c * <f^2>) = total``.

        The wout-table convention interpolates per-surface totals onto the
        requested ``surfaces`` and applies ``weights``; because linear
        interpolation is linear in the profile, that is exactly a fixed
        nonnegative combination ``c`` of the half-mesh surfaces (obtained
        here as the VJP of the interpolation).
        """
        surfaces = _as_1d(self.surfaces)
        weights = (jnp.ones((int(surfaces.shape[0]),)) if self.weights is None
                   else _as_1d(self.weights))
        probe = jnp.zeros_like(s_half)
        _, vjp = jax.vjp(
            lambda p: jnp.sum(weights * jnp.interp(surfaces, s_half, p)), probe)
        return vjp(jnp.asarray(1.0, dtype=probe.dtype))[0]

    def residuals_state(self, state: SpectralState, rt: SolverRuntime) -> jnp.ndarray:
        """Traceable flat residual vector with ``sum(r**2) = total_state``.

        The internal-grid analogue of :meth:`residuals` (wout tables): the
        pointwise weighted residual of :meth:`_pointwise_state` scaled by the
        square roots of the surface coefficients. This is the residual
        vector ``jac="implicit"`` passes to the least-squares driver for the
        full pointwise Gauss-Newton geometry.
        """
        r3d, s_half = self._pointwise_state(state, rt)
        c = self._surface_coefficients(s_half)
        return jnp.ravel(jnp.sqrt(c)[:, None, None] * r3d)

    def profile_state(self, state: SpectralState, rt: SolverRuntime) -> Array:
        """Traceable *weighted* per-surface QS totals at ``surfaces``.

        ``weights * interp(surfaces, <f^2> profile)`` from
        :meth:`_pointwise_state`; ``sum = total_state``.
        """
        r3d, s_half = self._pointwise_state(state, rt)
        profile = jnp.sum(r3d * r3d, axis=(1, 2))
        surfaces = _as_1d(self.surfaces)
        weights = (jnp.ones((int(surfaces.shape[0]),)) if self.weights is None
                   else _as_1d(self.weights))
        return weights * jnp.interp(surfaces, s_half, profile)

    def total_state(self, state: SpectralState, rt: SolverRuntime) -> Array:
        """Traceable scalar QS objective: ``sum(profile_state)`` (see there)."""
        return jnp.sum(self.profile_state(state, rt))


# ===========================================================================
# Practical scalar targets — pure functions of (SpectralState, SolverRuntime)
# ===========================================================================

# The canonical wout-parity scalars — aspect_ratio / volume (aspectratio.f
# boundary quadrature) and mean_iota / edge_iota (wout iotas / iotaf[-1]
# conventions) — live in statephysics.py (Item I.7 consolidation) and are
# re-exported here unchanged; ``iota_edge`` is the naming-flip alias of
# ``edge_iota`` (implicit.py exposes the mirror alias).


@functools.partial(jax.tree_util.register_dataclass, data_fields=["lower", "upper"], meta_fields=[])
@dataclass(frozen=True)
class Band:
    """The interval a term may occupy: its residual is the distance outside it.

    Use it as the ``target`` of an objective tuple through :func:`at_least`,
    :func:`at_most` or :func:`between`.  Inside the interval the residual row is
    exactly zero, so a limit is inert while it holds and does not compete with
    the main objective; once violated it acts as ``sqrt(weight) * distance``.
    ``lower`` and ``upper`` may be scalars or arrays that broadcast against a
    per-surface metric; ``None`` leaves that side open.
    """

    lower: Any = None
    upper: Any = None

    def __call__(self, value: Any) -> Any:
        """Return the distance of ``value`` outside the interval, zero inside."""
        below = 0.0 if self.lower is None else jnp.maximum(self.lower - value, 0.0)
        above = 0.0 if self.upper is None else jnp.maximum(value - self.upper, 0.0)
        return below + above


def at_least(lower: Any) -> Band:
    """Target ``value >= lower``: ``(opt.min_abs_iota, opt.at_least(0.42), 100.0)``."""
    return Band(lower=lower)


def at_most(upper: Any) -> Band:
    """Target ``value <= upper``: ``(opt.mirror_ratio, opt.at_most(0.2), 100.0)``."""
    return Band(upper=upper)


def between(lower: Any, upper: Any) -> Band:
    """Target ``lower <= value <= upper``; ``lower > upper`` is an error."""
    if np.any(np.asarray(lower) > np.asarray(upper)):
        raise ValueError(f"between needs lower <= upper, got {lower} > {upper}")
    return Band(lower, upper)


def stability_terms(
    inp: VmecInput,
    *,
    margin: float = 0.0,
    weight: float = 1.0,
    from_s: float = 0.0,
    edge_factor: float = 1.0,
) -> list[tuple[Callable, Band, np.ndarray]]:
    """Mercier and resistive-interchange stability limits as two objective tuples.

    VMEC's ``DMerc`` and ``D_R`` scale as ``PHIEDGE**-2``, so the rows act on
    the dimensionless ``PHIEDGE**2 * DMerc >= margin`` and
    ``PHIEDGE**2 * D_R <= -margin`` on the interior surfaces of the last grid of
    ``inp`` (the axis, the first surface and the edge are excluded).  Surfaces
    inward of ``from_s`` carry no weight, where the criteria follow the radial
    grid more than the configuration; the weight rises as
    ``1 + (edge_factor - 1) * s**4`` toward the edge.  Multiply the weights by a
    stage factor to bring the rows in gradually.  Call it once per run and reuse
    the list, so that every stage shares one compiled objective.
    """
    phi2 = float(inp.phiedge) ** 2
    intervals = int(np.asarray(inp.ns_array)[-1]) - 1
    s = flux_nodes(inp.aphi, intervals + 1)[0][2:-1]
    # The margin keeps surface i for an inclusive cutoff at i / intervals.
    included = s >= from_s - 1e-12
    weights = np.where(included, weight * (1.0 + (edge_factor - 1.0) * s**4), 0.0)

    def mercier(state: SpectralState, rt: SolverRuntime) -> Array:
        return phi2 * d_merc_state(state, rt)[2:-1]

    def resistive(state: SpectralState, rt: SolverRuntime) -> Array:
        return phi2 * glasser_d_r_state(state, rt, shear_epsilon=1.0e-8)[2:-1]

    return [(mercier, at_least(margin), weights), (resistive, at_most(-margin), weights)]


def _gap(value: Any, target: Any) -> Any:
    """Residual of one term: ``value - target``, or the distance outside a :class:`Band`."""
    return target(value) if isinstance(target, Band) else value - target


def _band_key(target: Any) -> Any:
    """Hashable content of a :class:`Band` target for the problem cache key."""
    if not isinstance(target, Band):
        return None
    return tuple(None if b is None else np.asarray(b, dtype=float).tobytes()
                 for b in (target.lower, target.upper))


def report_targets(
    eq: Equilibrium,
    *,
    aspect: float | None = None,
    aspect_rtol: float = 0.05,
    iota_floor: float | None = None,
    well_floor: float | None = None,
    mirror_limit: float | None = None,
    elongation_limit: float | None = None,
    extra: Sequence[tuple[str, float, float, str]] = (),
) -> bool:
    """Print one line saying whether an optimized equilibrium met its targets.

    Keyword targets are checked on ``eq``: ``aspect`` within ``aspect_rtol``,
    ``iota_floor`` on the profile minimum of ``|iota|``, ``well_floor`` on the
    magnetic well, and the mirror-ratio and elongation limits as ceilings.  ``extra``
    rows are ``(name, value, bound, "min" | "max")``.  Returns whether all
    were met.
    """
    state, rt = eq.solution, eq.solver_context

    def value(function):
        return float(np.asarray(function(state, rt)))

    rows = list(extra)
    if aspect is not None:
        a = value(aspect_ratio)
        rows += [("aspect", a, aspect * (1 - aspect_rtol), "min"),
                 ("aspect", a, aspect * (1 + aspect_rtol), "max")]
    for name, function, bound, kind in (
            ("min |iota|", min_abs_iota, iota_floor, "min"),
            ("magnetic well", magnetic_well, well_floor, "min"),
            ("mirror ratio", mirror_ratio, mirror_limit, "max"),
            ("elongation", max_elongation, elongation_limit, "max")):
        if bound is not None:
            rows.append((name, value(function), bound, kind))
    unmet = [f"{name} {v:.4g} {'below' if kind == 'min' else 'above'} {bound:.4g}"
             for name, v, bound, kind in rows
             if not (v >= bound if kind == "min" else v <= bound)]
    print("Targets met." if not unmet else "Targets NOT met: " + "; ".join(unmet) + ".")
    return not unmet


def mirror_ratio(state: SpectralState, rt: SolverRuntime, *, s_index: int = -1) -> Array:
    """Mirror ratio ``(Bmax - Bmin) / (Bmax + Bmin)`` on one half-mesh surface.

    Note the convention: this is the ``|B|`` *modulation depth* on a surface, the
    standard QI optimization knob, not ``R_m = Bmax / Bmin``.  The two are
    related by ``R_m = (1 + m) / (1 - m)``.  The open-mirror lane reports
    ``R_m`` proper (``R_m,axis`` per well and ``R_m,LCFS`` separately) through
    :mod:`vmex.mirror.metrics`.

    ``|B|`` is evaluated on the solver's internal angular grid from the
    half-mesh field state (``|B|^2 = 2 (bsq - p)``, ``bcovar.f``); ``s_index``
    selects the half-mesh surface (default: outermost).  Hard max/min, smooth
    almost everywhere; at an exact tie the derivative is one valid subgradient
    (:func:`~vmex.core.statephysics._hard_max`).
    """
    _, _, _, fields, _ = _field_chain(state, rt)
    bsq = jnp.asarray(fields.total_pressure) - jnp.asarray(fields.pressure)[:, None, None]
    bmag = jnp.sqrt(jnp.maximum(2.0 * bsq[s_index],
                                jnp.asarray(jnp.finfo(bsq.dtype).tiny, dtype=bsq.dtype)))
    bmax, bmin = _hard_max(bmag), _hard_min(bmag)
    return (bmax - bmin) / (bmax + bmin)


def magnetic_well(state: SpectralState, rt: SolverRuntime) -> Array:
    """simsopt's ``Vmec.vacuum_well`` proxy ``(V'(0) - V'(1)) / V'(0)``.

    ``V' = dV/ds``, with ``s`` the normalized toroidal flux, is the half-mesh
    ``vp / phips`` (``bcovar.f``) up to a constant. Its endpoints are linear
    extrapolations in ``s``; positive values mean a favorable well.
    """
    _, _, _, _, energies = _field_chain(state, rt)
    dvol = jnp.abs(jnp.asarray(energies.vp)[1:] / jnp.asarray(rt.setup.phips)[1:])
    s = flux_nodes(rt.setup.aphi, dvol.size + 1)[1]
    v0 = dvol[0] - s[0] * (dvol[1] - dvol[0]) / (s[1] - s[0])
    v1 = dvol[-1] + (1.0 - s[-1]) * (dvol[-1] - dvol[-2]) / (s[-1] - s[-2])
    v0_safe = jnp.where(v0 != 0.0, v0, jnp.ones_like(v0))
    return jnp.where(v0 != 0.0, (v0 - v1) / v0_safe, 0.0)


def weighted_magnetic_well(state: SpectralState, rt: SolverRuntime, *, inner, outer) -> Array:
    """``sum((w1 - w2) V') / sum((w1 + w2) V')`` on the half mesh, with ``w1 = inner(s)``.

    ``s`` is the normalized toroidal flux and ``V'`` the volume of each cell.
    Positive means a favorable well between the regions the weights select,
    without the endpoint extrapolation of :func:`magnetic_well`.
    """
    _, _, _, _, energies = _field_chain(state, rt)
    vp = jnp.abs(jnp.asarray(energies.vp))[1:]
    s = jnp.asarray(flux_nodes(rt.setup.aphi, vp.size + 1)[1])
    w1, w2 = inner(s), outer(s)
    return jnp.sum((w1 - w2) * vp) / jnp.sum((w1 + w2) * vp)


def d_merc(eq) -> jnp.ndarray:
    """Mercier stability criterion profile ``DMerc(s)`` (full mesh).

    Positive interior values indicate Mercier stability.  Evaluated through
    the parity-proven wout engine (:func:`vmex.core.nyquist.mercier_and_jxb`
    via :func:`~vmex.core.wout.wout_from_state`), host NumPy, so this
    objective is finite-difference-only (not jit/AD transparent; the first
    two surfaces and the edge carry the usual near-axis noise, so practical
    targets should penalize e.g. ``min(DMerc[2:-1], 0)``).  Accepts an
    :class:`Equilibrium` or any wout-like object.  Use traceable
    :func:`mercier_stability_residual` with ``jac="implicit"``.  Both
    symmetry modes are supported; the ``lasym`` lane is validated per-term
    against live VMEC2000 output (``tests/test_vmec2000_live.py``).
    """
    wout = eq.wout if isinstance(eq, Equilibrium) else eq
    return jnp.asarray(np.asarray(wout.DMerc, dtype=float))


def l_grad_b(eq, *, s_index: int = -1, ntheta: int = 24, nphi: int = 24) -> Array:
    """Magnetic-gradient scale length ``min L_grad_B`` on one half-mesh surface.

    ``L_grad_B = ``|B|`` sqrt(2 / (grad B : grad B))`` (squared Frobenius norm of
    the Cartesian field-gradient tensor), the Kappel/Landreman
    coil-complexity / compactness proxy.  Evaluated from the wout tables of
    the converged state (``bsupumnc/bsupvmnc`` Nyquist spectra, spectral
    angular derivatives of ``rmnc/zmns``, native half/full-mesh radial finite
    differences, one-sided at the edge); the pointwise math lives in
    :func:`vmex.core.statephysics._lgradb_grid`, shared with the traceable
    :func:`l_grad_b_state`.

    Returns the (hard) minimum over a uniform ``(theta, phi)`` grid on the
    selected surface (``s_index`` indexes the ``ns``-long half-mesh arrays;
    default edge).  Larger is better; a practical least-squares term is
    ``max(1/L - 1/threshold, 0)``.  Symmetric configurations only; asymmetric
    inputs raise instead of silently dropping their sine/cosine partners.
    Accepts an :class:`Equilibrium` or wout-like.  Host-NumPy wout tables ->
    finite-difference-only; use :func:`l_grad_b_state` for ``jac="implicit"``.
    """
    wout = eq.wout if isinstance(eq, Equilibrium) else eq
    if bool(wout.lasym):
        raise NotImplementedError(
            "l_grad_b supports stellarator-symmetric equilibria only "
            "(lasym = False); asymmetric Fourier partners are not ignored"
        )
    grid = _lgradb_grid(
        xm=jnp.asarray(np.asarray(wout.xm, dtype=float)),
        xn=jnp.asarray(np.asarray(wout.xn, dtype=float)),
        xm_nyq=jnp.asarray(np.asarray(wout.xm_nyq, dtype=float)),
        xn_nyq=jnp.asarray(np.asarray(wout.xn_nyq, dtype=float)),
        rmnc=jnp.asarray(np.asarray(wout.rmnc, dtype=float)),
        zmns=jnp.asarray(np.asarray(wout.zmns, dtype=float)),
        bsupumnc=jnp.asarray(np.asarray(wout.bsupumnc, dtype=float)),
        bsupvmnc=jnp.asarray(np.asarray(wout.bsupvmnc, dtype=float)),
        ns=int(wout.ns), nfp=int(wout.nfp),
        s_index=s_index, ntheta=ntheta, nphi=nphi,
    )
    return _hard_min(grid)


def l_grad_b_state(
    state: SpectralState,
    rt: SolverRuntime,
    *,
    s_index: int = -1,
    ntheta: int = 24,
    nphi: int = 24,
    softmin_k: float | None = None,
) -> Array:
    """Traceable ``min L_grad_B`` of a core state (implicit-adjoint ready).

    The ``(state, runtime)`` lane of :func:`l_grad_b`: identical convention
    and grid, with the wout coefficient tables rebuilt traceably from the
    state (:func:`~vmex.core.statephysics._lgradb_state_tables`, the
    ``wrout.f`` Nyquist analysis as jnp einsums) and the same radial
    finite-difference stencils, so the default hard minimum matches the wout
    lane to float round-off.  Fully jnp: usable directly as a two-positional
    objective term under ``jac="implicit"``.

    ``softmin_k`` selects the reduction: ``None`` (default) is the hard
    ``min``, exact, differentiable almost everywhere, but its gradient
    jumps when the minimizing gridpoint switches (at an exact tie it is one
    valid subgradient, :func:`~vmex.core.statephysics._hard_max`).  A float ``k`` [1/m]
    returns the smooth soft minimum ``-logsumexp(-k * L) / k``, a lower
    bound on the hard minimum within ``log(ntheta * nphi) / k`` (about
    ``6.4 / k`` m at the default 24x24 grid; ``k = 50`` biases a ~1 m scale
    length by < 0.13 m).  Optimize smooth, report the hard minimum.
    """
    tables = _lgradb_state_tables(state, rt)
    grid = _lgradb_grid(s_index=s_index, ntheta=ntheta, nphi=nphi, **tables)
    if softmin_k is None:
        return _hard_min(grid)
    k = jnp.asarray(float(softmin_k), dtype=grid.dtype)
    return -jax.scipy.special.logsumexp(-k * grid) / k


def l_grad_b_excess_state(
    state: SpectralState, rt: SolverRuntime, *, target: float,
    s_index: int = -1, ntheta: int = 24, nphi: int = 24,
) -> Array:
    """Pointwise rows ``max(target / L_grad_B - 1, 0)``: one per grid point.

    Unlike the scalar minimum, every point below ``target`` drives its own
    Gauss-Newton row, and the rows are zero once the target is met.
    """
    grid = _lgradb_grid(s_index=s_index, ntheta=ntheta, nphi=nphi, **_lgradb_state_tables(state, rt))
    return jnp.ravel(jnp.maximum(target / grid - 1.0, 0.0))


# ===========================================================================
# Boundary degrees of freedom + scipy least-squares driver
# ===========================================================================


def _dof_modes(inp: VmecInput, max_mode: int | tuple[int, int]) -> list[tuple[int, int]]:
    """Canonical (m, n) list for the boundary dofs at ``max_mode``.

    ``max_mode`` caps ``m`` and ``|n|`` alike, or as a pair ``(m_max, n_max)``
    caps them apart (``(mpol - 1, ntor)`` is every mode of the deck); the
    deck's ``mpol - 1`` and ``ntor`` cap both.

    ``m = 0`` keeps only ``n >= 1`` (negative-``n`` m=0 cosine modes are
    redundant, the m=0 sine modes are their sign flips, and ``RBC(0, 0)`` (the major radius)
    stays fixed to remove the trivial scale direction,
    exactly like the simsopt QS examples fix the major radius).
    """
    m_cap, n_cap = max_mode if isinstance(max_mode, tuple) else (max_mode, max_mode)
    m_max = min(int(m_cap), int(inp.mpol) - 1)
    n_max = min(int(n_cap), int(inp.ntor))
    out: list[tuple[int, int]] = []
    for m in range(0, m_max + 1):
        for n in range(-n_max, n_max + 1):
            if m == 0 and n <= 0:
                continue
            out.append((m, n))
    return out


#: Boundary Fourier families in packing order; the first two for a
#: stellarator-symmetric boundary, all four when ``inp.lasym``.
_BOUNDARY_FAMILIES = ("rbc", "zbs", "rbs", "zbc")


def _n_boundary_families(inp: VmecInput) -> int:
    """Packed boundary Fourier families: 2 (``rbc``/``zbs``) for a
    stellarator-symmetric boundary, 4 (``rbc``/``zbs``/``rbs``/``zbc``) when
    ``inp.lasym``, the non-stellarator-symmetric families of up-down-asymmetric
    tokamaks and reconstruction.
    """
    return 4 if bool(inp.lasym) else 2


def boundary_dof_names(
    inp: VmecInput, max_mode: int | tuple[int, int], *, vary_major_radius: bool = False,
) -> list[str]:
    """Human-readable labels ("RBC(n,m)" / "ZBS(n,m)", INDATA index order).

    For ``lasym`` boundaries the non-symmetric ``RBS(n,m)`` / ``ZBC(n,m)``
    families are appended (same ``(m, n)`` order as the symmetric block).
    """
    modes = _dof_modes(inp, max_mode)
    names = [f"{family.upper()}({n},{m})"
             for family in _BOUNDARY_FAMILIES[:_n_boundary_families(inp)]
             for (m, n) in modes]
    if vary_major_radius:
        names.append("RBC(0,0)")
    return names


def pack_boundary(
    inp: VmecInput, max_mode: int | tuple[int, int], *, vary_major_radius: bool = False,
) -> np.ndarray:
    """Flat boundary-dof vector (see :func:`_dof_modes`).

    Inverse of :func:`unpack_boundary`; ``RBC(0,0)`` is excluded by default
    (fixed major radius) and appended when ``vary_major_radius=True``. For a
    stellarator-symmetric boundary the layout is
    ``[rbc..., zbs...]``; for ``lasym`` the non-symmetric families are appended
    as ``[rbc..., zbs..., rbs..., zbc...]`` (four families, the same
    ``m = 0 / RBC(0,0)`` fixing convention applies to every family, so the
    rigid vertical shift ``ZBC(0,0)`` and the identically-zero ``RBS(0,0)`` are
    excluded too).
    """
    modes = _dof_modes(inp, max_mode)
    ntor = int(inp.ntor)
    vals = [np.asarray(getattr(inp, family), dtype=float)[n + ntor, m]
            for family in _BOUNDARY_FAMILIES[:_n_boundary_families(inp)]
            for (m, n) in modes]
    if vary_major_radius:
        vals.append(np.asarray(inp.rbc, dtype=float)[ntor, 0])
    return np.asarray(vals, dtype=float)


def boundary_arrays_from_x(
    inp: VmecInput, x, max_mode: int | tuple[int, int], *, vary_major_radius: bool = False,
) -> tuple[Array, ...]:
    """Traceable boundary coefficient arrays reconstructed from ``x``.

    The default returns ``(rbc, zbs)``; an asymmetric input returns ``(rbs, zbc)``. ``vary_major_radius=True`` appends ``RBC(0,0)``
    to the decision vector without introducing the identically-zero
    ``ZBS(0,0)`` direction.
    """
    modes = _dof_modes(inp, max_mode)
    nm, ntor = len(modes), int(inp.ntor)
    nfam = _n_boundary_families(inp)
    expected = nfam * nm + int(vary_major_radius)
    x = jnp.asarray(x).ravel()
    if x.shape[0] != expected:
        raise ValueError(f"expected {expected} boundary dofs, got {x.shape[0]}")
    rows = jnp.asarray([n + ntor for m, n in modes])
    columns = jnp.asarray([m for m, n in modes])
    arrays = [jnp.asarray(getattr(inp, family)).at[rows, columns].set(x[i * nm:(i + 1) * nm])
              for i, family in enumerate(_BOUNDARY_FAMILIES[:nfam])]
    if vary_major_radius:
        arrays[0] = arrays[0].at[ntor, 0].set(x[nfam * nm])
    return tuple(arrays)


def unpack_boundary(
    inp: VmecInput, x, max_mode: int | tuple[int, int], *, vary_major_radius: bool = False,
) -> VmecInput:
    """New :class:`VmecInput` with the boundary dofs ``x`` applied.

    Handles both the 2-family symmetric layout and the 4-family ``lasym``
    layout (see :func:`pack_boundary`).
    """
    modes = _dof_modes(inp, max_mode)
    nm = len(modes)
    x = np.asarray(x, dtype=float).ravel()
    nfam = _n_boundary_families(inp)
    expected = nfam * nm + int(vary_major_radius)
    if x.size != expected:
        raise ValueError(f"expected {expected} dofs, got {x.size}")
    ntor = int(inp.ntor)
    arrays = {}
    for i, family in enumerate(_BOUNDARY_FAMILIES[:nfam]):
        arrays[family] = np.array(getattr(inp, family), dtype=float, copy=True)
        for k, (m, n) in enumerate(modes):
            arrays[family][n + ntor, m] = x[i * nm + k]
    if vary_major_radius:
        arrays["rbc"][ntor, 0] = x[nfam * nm]
    return dataclasses.replace(inp, **arrays)


#: curtor dof storage scale (dof = CURTOR/1e6, i.e. MA) — keeps the trust
#: region O(1) alongside the boundary dofs.
_CURTOR_SCALE = 1.0e6


def _current_uses_spline(inp: VmecInput) -> bool:
    return "spline" in str(inp.pcurr_type).strip().lower()


def _current_values(inp: VmecInput, k: int) -> np.ndarray:
    source = inp.ac_aux_f if _current_uses_spline(inp) else inp.ac
    return np.asarray(source, dtype=float)[:k]


def resample_current_profile(
    inp: VmecInput,
    n_spline: int,
    *,
    kind: str = "cubic_spline_ip",
) -> VmecInput:
    """Represent the current shape on ``n_spline`` uniform spline knots.

    The existing enclosed-current profile is differentiated and sampled at
    the new knots, so continuation preserves ``I(s)`` before the new knot
    values are optimized.  ``CURTOR`` remains the independent amplitude.
    ``kind`` may be ``cubic_spline_ip`` or ``akima_spline_ip``.
    """
    if int(inp.ncurr) != 1:
        raise ValueError("current-profile resampling requires ncurr = 1")
    n_spline = int(n_spline)
    if n_spline < 2:
        raise ValueError("n_spline must be at least 2")
    kind = str(kind).strip().lower()
    if kind not in ("cubic_spline_ip", "akima_spline_ip"):
        raise ValueError("kind must be 'cubic_spline_ip' or 'akima_spline_ip'")
    from .profiles import current

    knots = jnp.linspace(0.0, 1.0, n_spline)
    # At exactly s=1, jnp.minimum's chosen generalized derivative averages
    # the profile derivative with the clamp's zero derivative. Sample the
    # physical one-sided edge derivative instead.
    sample_knots = knots.at[-1].set(jnp.nextafter(knots[-1], knots[-2]))
    enclosed = lambda s: current(  # noqa: E731
        inp.pcurr_type, inp.ac, inp.ac_aux_s, inp.ac_aux_f, s,
        bloat=inp.bloat)
    values = jax.vmap(jax.grad(enclosed))(sample_knots)
    return dataclasses.replace(
        inp, pcurr_type=kind, ac_aux_s=np.asarray(knots),
        ac_aux_f=np.asarray(values))


def _current_dof_setup(inp: VmecInput, current_dofs: int | None) -> tuple[int, float]:
    """Validate the optional AC/CURTOR dof block of :func:`least_squares`.

    Returns ``(k, current_scale)``: ``k`` leading ``AC`` coefficients or
    current-spline values are freed (0 disables the block); the dof vector
    then gains ``k + 1`` trailing entries followed by ``curtor/1e6``.
    A spline must retain at least one fixed ordinate because VMEC normalizes
    its profile by the edge integral; freeing every ordinate as well as
    ``CURTOR`` would add an exact scale-null direction.
    ``current_scale`` is the maximum selected coefficient magnitude frozen
    from the seed input. VMEC normalizes the profile by its edge integral,
    so the magnitude over the selected block sets the trust-region unit.
    This is ampere-scale for the Zenodo/self_consistent_bootstrap decks and
    O(1) for shape-normalized decks. The spec's ``|curtor|`` is the fallback
    when the seed AC block is all zero.
    """
    if not current_dofs:
        return 0, 1.0
    k = int(current_dofs)
    if k <= 0:
        raise ValueError(f"current_dofs must be a positive int, got {current_dofs!r}")
    if int(inp.ncurr) != 1:
        raise ValueError("current_dofs requires ncurr = 1 (prescribed current)")
    kind = str(inp.pcurr_type).strip().lower()
    if "line_segment" in kind:
        raise ValueError(
            "current_dofs supports AC coefficients or spline knot values, "
            f"not pcurr_type={inp.pcurr_type!r}")
    source = inp.ac_aux_f if _current_uses_spline(inp) else inp.ac
    size = int(np.asarray([] if source is None else source).size)
    if k > size:
        label = "current-spline knot" if _current_uses_spline(inp) else "dense AC"
        raise ValueError(f"current_dofs = {k} exceeds the {label} length {size}")
    if _current_uses_spline(inp) and k == size:
        raise ValueError(
            "current_dofs must be smaller than the number of current-spline "
            "knots; leave one ordinate fixed because CURTOR sets the amplitude")
    # Scale only the coefficients that are actually varied. High-order
    # monomial fits can contain large cancelling coefficients outside this
    # block; letting those set the scale makes the selected dofs unusably tiny.
    ac_scale = float(np.max(np.abs(_current_values(inp, k))))
    if ac_scale == 0.0:
        ac_scale = max(abs(float(inp.curtor)), 1.0)
    return k, ac_scale


def _pack_current(inp: VmecInput, k: int, ac_scale: float) -> np.ndarray:
    """Scaled ``[ac_0..ac_{k-1}, curtor]`` dof block (see :func:`_current_dof_setup`)."""
    return np.concatenate([_current_values(inp, k) / ac_scale,
                           [float(inp.curtor) / _CURTOR_SCALE]])


def _apply_current(inp: VmecInput, xc, k: int, ac_scale: float) -> VmecInput:
    """New :class:`VmecInput` with the scaled current dof block ``xc`` applied."""
    xc = np.asarray(xc, dtype=float).ravel()
    if xc.size != k + 1:
        raise ValueError(f"expected {k + 1} current dofs, got {xc.size}")
    if _current_uses_spline(inp):
        values = np.array(inp.ac_aux_f, dtype=float, copy=True)
        values[:k] = xc[:k] * ac_scale
        return dataclasses.replace(
            inp, ac_aux_f=values, curtor=float(xc[k]) * _CURTOR_SCALE)
    values = np.array(inp.ac, dtype=float, copy=True)
    values[:k] = xc[:k] * ac_scale
    return dataclasses.replace(inp, ac=values, curtor=float(xc[k]) * _CURTOR_SCALE)


def _accepts_state_runtime(fun: Callable) -> bool:
    """Whether ``fun`` takes two required positional ``(state, runtime)`` args."""
    try:
        params = [p for p in inspect.signature(fun).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        return len(params) >= 2 and params[1].default is inspect.Parameter.empty
    except (TypeError, ValueError):  # builtins / partials without signature
        return False


def _call_term(fun: Callable, eq: Equilibrium) -> np.ndarray:
    """Evaluate an objective callable against an :class:`Equilibrium`.

    Callables with two or more positional parameters are treated as pure
    ``(state, runtime)`` functions (the scalar targets above); single-argument
    callables receive the :class:`Equilibrium` (e.g.
    ``QuasisymmetryRatioResidual.J`` or user lambdas).
    """
    value = (fun(eq.state, eq.runtime) if _accepts_state_runtime(fun)
             else fun(eq))
    return np.atleast_1d(np.asarray(jax.device_get(value), dtype=float)).ravel()


def _term_name(function: Callable) -> str:
    """Concise stable label for one objective tuple callable."""
    owner = getattr(function, "__self__", function)
    return str(getattr(owner, "name", getattr(function, "__name__", type(owner).__name__)))


def _least_squares_weight(weight: Any, semantics: str) -> float | np.ndarray:
    """Convert a scalar or per-residual-row tuple weight to its row scale."""
    values = np.asarray(weight, dtype=float)
    if values.ndim > 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("least-squares weight must be a finite scalar or 1-D array")
    if semantics == "cost":
        if np.any(values < 0.0):
            raise ValueError("least-squares weights must be non-negative")
        values = np.sqrt(values)
    return float(values) if values.ndim == 0 else values


def _ess_scale(
    inp: VmecInput, max_mode: int | tuple[int, int], alpha: float, *, vary_major_radius: bool = False,
) -> np.ndarray:
    """Exponential Spectral Scaling (ESS) trust-region weights per dof.

    ``x_scale[i] = exp(-alpha * max(|m_i|, |n_i|)) / exp(-alpha)``, higher
    (m, n) boundary harmonics get proportionally smaller trust-region steps,
    which stabilizes staged ``max_mode`` continuation from crude seeds.
    Passed to scipy as ``x_scale`` (the ``use_ess``/``ess_alpha`` options).
    """
    modes = _dof_modes(inp, max_mode)
    levels = np.asarray([max(abs(m), abs(n)) for (m, n) in modes]
                        * _n_boundary_families(inp), dtype=float)
    if vary_major_radius:
        levels = np.concatenate([levels, [1.0]])
    if alpha <= 0.0:
        return np.ones_like(levels)
    return np.exp(-alpha * levels) / np.exp(-alpha)


class _Dofs:
    """Decision-vector layout of one optimization stage.

    The boundary Fourier block (:func:`pack_boundary`), the optional
    ``RBC(0,0)`` entry, and the optional trailing ``AC``/``CURTOR`` block
    (:func:`_current_dof_setup`); every driver packs, unpacks, names and
    scales its vector through this one object.
    """

    def __init__(self, inp: VmecInput, max_mode: int | tuple[int, int], vary_major_radius: bool,
                 current_dofs: int | None):
        self.inp, self.max_mode = inp, _mode_cap(max_mode)
        self.vary_major_radius = bool(vary_major_radius)
        self.k, self.ac_scale = _current_dof_setup(inp, current_dofs)
        self.nboundary = (_n_boundary_families(inp) * len(_dof_modes(inp, max_mode))
                          + int(vary_major_radius))
        self.ndof = self.nboundary + (self.k + 1 if self.k else 0)

    def pack(self, source: VmecInput | None = None) -> np.ndarray:
        """Decision vector of ``source`` (default: the stage input)."""
        source = self.inp if source is None else source
        x = pack_boundary(source, self.max_mode, vary_major_radius=self.vary_major_radius)
        if self.k:
            x = np.concatenate([x, _pack_current(source, self.k, self.ac_scale)])
        return x

    def unpack(self, x) -> VmecInput:
        """Stage input with the decision vector ``x`` applied."""
        x = np.asarray(x)
        result = unpack_boundary(self.inp, x[:self.nboundary], self.max_mode,
                                 vary_major_radius=self.vary_major_radius)
        if self.k:
            result = _apply_current(result, x[self.nboundary:], self.k, self.ac_scale)
        return result

    def boundary_arrays(self, x) -> tuple[Array, ...]:
        """Traceable boundary arrays of the leading boundary block of ``x``."""
        return boundary_arrays_from_x(self.inp, x[:self.nboundary], self.max_mode,
                                      vary_major_radius=self.vary_major_radius)

    def names(self) -> list[str]:
        """Labels in packing order."""
        names = boundary_dof_names(self.inp, self.max_mode,
                                   vary_major_radius=self.vary_major_radius)
        if self.k:
            label = "AC_AUX_F" if _current_uses_spline(self.inp) else "AC"
            names += [f"{label}({j})/{self.ac_scale:.6g}" for j in range(self.k)]
            names.append("CURTOR/1e6")
        return names

    def ess_scales(self, alpha: float) -> np.ndarray:
        """ESS trust-region scales; current dofs are O(1) by construction."""
        scales = _ess_scale(self.inp, self.max_mode, float(alpha),
                            vary_major_radius=self.vary_major_radius)
        return np.concatenate([scales, np.ones(self.k + 1)]) if self.k else scales


_IMPLICIT_JACOBIAN_METHODS = {
    "auto": "auto",
    "block_tridiagonal": "block",
    "forward_gmres": "gmres",
    "reverse_adjoint": "reverse",
}

_IMPLICIT_JACOBIAN_DESCRIPTIONS = {
    "auto": "automatic exact method selected from the objective shape",
    "block_tridiagonal": "block-tridiagonal equilibrium response",
    "forward_gmres": "one forward GMRES response per decision variable",
    "reverse_adjoint": "one reverse adjoint per residual row",
}


def _make_finite_difference_problem(
    inp: VmecInput,
    *,
    objective_terms: Sequence[tuple[Callable, float, Any]],
    loss: Callable | None,
    max_mode: int,
    vary_major_radius: bool,
    x0: np.ndarray | None,
    current_dofs: int | None,
    weight_semantics: str,
    fd_method: str,
    fd_rel_step: float | None,
    workers: int | None,
    bounds: Any,
    use_ess: bool,
    ess_alpha: float,
    solve_kwargs: dict[str, Any],
    initial_state: SpectralState | None,
    device: Any,
    problem_class: type[VmecProblem],
) -> VmecProblem:
    """Build the opaque-host derivative lane used by :func:`make_problem`."""
    from .parallel import finite_difference_gradient, finite_difference_jacobian

    if weight_semantics not in ("cost", "residual"):
        raise ValueError("weight_semantics must be 'cost' or 'residual'")
    dofs = _Dofs(inp, max_mode, vary_major_radius, current_dofs)
    x0 = np.asarray(dofs.pack() if x0 is None else x0, dtype=float)
    solve_kwargs.setdefault("device", device)
    input_from_x, x_from_input = dofs.unpack, dofs.pack

    holder: dict[str, Any] = {
        "cache": None,
        "failed_trials": 0,
        "derivative_fallbacks": 0,
    }
    lock = RLock()

    def equilibrium(x: np.ndarray) -> Equilibrium:
        key = FunctionProblem._key(np.asarray(x, dtype=float))
        with lock:
            cached = holder["cache"]
            if cached is not None and cached[0] == key:
                return cached[1]
        solved = solve_equilibrium(
            input_from_x(x), initial_state=initial_state, **solve_kwargs)
        with lock:
            holder["cache"] = (key, solved)
        return solved

    weights = []
    for function, target, weight in objective_terms:
        scale = _least_squares_weight(weight, weight_semantics)
        weights.append((function, target if isinstance(target, Band) else float(target), scale))

    def raw_residual(x: np.ndarray) -> np.ndarray:
        eq = equilibrium(x)
        return np.concatenate([
            scale * _gap(_call_term(function, eq), target)
            for function, target, scale in weights
        ])

    def raw_scalar(x: np.ndarray) -> float:
        eq = equilibrium(x)
        if loss is not None:
            return float(np.asarray(_call_term(loss, eq)).squeeze())
        rows = raw_residual(x)
        return 0.5 * float(rows @ rows)

    # The seed is strict and establishes output shape.  Subsequent failed
    # probes receive a deterministic finite penalty so parallel FD completes.
    initial_parts = None if loss is not None else [
        scale * _gap(_call_term(function, equilibrium(x0)), target)
        for function, target, scale in weights
    ]
    initial_rows = None if initial_parts is None else np.concatenate(initial_parts)
    initial_value = raw_scalar(x0)
    if not np.isfinite(initial_value):
        raise FloatingPointError("non-finite objective at the initial point")
    if initial_rows is not None and (
        initial_rows.size == 0 or not np.all(np.isfinite(initial_rows))
    ):
        raise FloatingPointError("non-finite or empty residual at the initial point")
    penalty_scale = np.maximum(np.abs(x0), 1.0e-2)

    def failure_magnitude(x: np.ndarray) -> float:
        return 1.0e6 * (1.0 + np.linalg.norm((np.asarray(x) - x0) / penalty_scale))

    def residual(x: np.ndarray) -> np.ndarray:
        try:
            rows = raw_residual(x)
        except Exception as error:
            if out_of_memory(error):
                raise
            with lock:
                holder["failed_trials"] += 1
            return np.full(
                initial_rows.shape,
                failure_magnitude(x) / np.sqrt(initial_rows.size),
            )
        return np.where(np.isfinite(rows), rows, failure_magnitude(x))

    def scalar(x: np.ndarray) -> float:
        try:
            value = raw_scalar(x)
        except Exception as error:
            if out_of_memory(error):
                raise
            with lock:
                holder["failed_trials"] += 1
            return 0.5 * failure_magnitude(x) ** 2
        return value if np.isfinite(value) else 0.5 * failure_magnitude(x) ** 2

    fd_kwargs = {
        "method": fd_method,
        "rel_step": fd_rel_step,
        "workers": workers,
    }
    scales = dofs.ess_scales(ess_alpha) if use_ess else None
    starts = np.cumsum([0] + ([] if initial_parts is None else [p.size for p in initial_parts]))
    term_slices = tuple(
        (_term_name(function), int(starts[j]), int(starts[j + 1]))
        for j, (function, _target, _weight) in enumerate(objective_terms)
    )
    common = dict(
        names=dofs.names(),
        bounds=bounds,
        scales=scales,
        input_from_x=input_from_x,
        x_from_input=x_from_input,
        equilibrium_from_x=equilibrium,
        boundary_from_x=lambda x: dofs.boundary_arrays(np.asarray(x)),
        metadata={
            "derivative_method": "finite_difference",
            "derivative_description": (
                "numerical derivatives from independent equilibrium re-solves"
            ),
            "fd_method": fd_method,
            "workers": workers,
            "weight_semantics": weight_semantics,
            "weight_description": (
                "weight multiplies squared cost"
                if weight_semantics == "cost"
                else "weight multiplies residual"
            ),
            "max_mode": max_mode,
            "vary_major_radius": vary_major_radius,
            "term_slices": term_slices,
            "holder": holder,
            "input": inp,
        },
    )
    if loss is not None:
        return problem_class(
            x0,
            fun=scalar,
            grad=lambda x: finite_difference_gradient(scalar, x, **fd_kwargs),
            **common,
        )
    return problem_class(
        x0,
        fun=scalar,
        residual=residual,
        residual_jac=lambda x: finite_difference_jacobian(residual, x, **fd_kwargs),
        **common,
    )


def _restart_source(restart_from: Any, inp: VmecInput) -> Any:
    """An :class:`Equilibrium`'s own state when its mode table matches ``inp``.

    Its wout (dozens of eager op compiles) is built only to remap modes.
    """
    if not isinstance(restart_from, Equilibrium):
        return restart_from
    same = all(getattr(restart_from.inp, k) == getattr(inp, k)
               for k in ("mpol", "ntor", "nfp", "lasym"))
    return restart_from.state if same else restart_from.wout


def _with_forward_controls(
    inp: VmecInput,
    ftol: float | None,
    max_iterations: int | None,
) -> VmecInput:
    """Return ``inp`` with optional final-stage solve controls replaced."""
    if ftol is not None and (not np.isfinite(ftol) or ftol <= 0.0):
        raise ValueError("forward_ftol must be finite and positive")
    if max_iterations is not None and int(max_iterations) <= 0:
        raise ValueError("forward_max_iterations must be positive")
    if ftol is None and max_iterations is None:
        return inp
    ftol_array = np.asarray(inp.ftol_array, dtype=float).copy()
    niter_array = np.asarray(inp.niter_array, dtype=int).copy()
    if ftol is not None:
        ftol_array[-1] = float(ftol)
    if max_iterations is not None:
        niter_array[-1] = int(max_iterations)
    return dataclasses.replace(inp, ftol_array=ftol_array, niter_array=niter_array)


def make_problem(
    inp: VmecInput,
    *,
    objective_terms: Sequence[tuple[Callable, float, Any]] | None = None,
    loss: Callable | None = None,
    max_mode: int | tuple[int, int] = 1,
    vary_major_radius: bool = False,
    x0: np.ndarray | None = None,
    current_dofs: int | None = None,
    derivative_method: str = "implicit",
    fd_method: str = "3-point",
    fd_rel_step: float | None = None,
    workers: int | None = None,
    weight_semantics: str = "cost",
    jacobian_batch_size: int | str | None = "auto",
    implicit_jacobian_method: str = "auto",
    adjoint_tol: float = 1e-6,
    jacobian_adjoint_tol: float = 1e-4,
    jacobian_adjoint_maxiter: int = 10,
    adjoint_maxiter: int = 300,
    max_fsq_ratio: float = 1.0e2,
    refine_tol: float = 1.0e-10,
    probe_workers: int | None = None,
    forward_ftol: float | None = None,
    forward_max_iterations: int | None = None,
    hot_restart: bool = True,
    warm_start: str | None = "perturbation",
    use_ess: bool = True,
    ess_alpha: float = 1.2,
    evaluation_progress: bool = False,
    bounds: Any = None,
    device: Any = AUTO,
    solve_kwargs: dict | None = None,
    restart_from: Any = None,
    progress: bool = False,
    report_interval: float = 10.0,
    progress_stream: Any = None,
    problem_class: type[VmecProblem] = VmecProblem,
) -> VmecProblem:
    """Build optimizer-neutral VMEC objective and derivative callables.

    Exactly one of ``objective_terms`` and ``loss`` is required.  With the
    default ``weight_semantics="cost"``, tuple weight ``w`` multiplies the
    squared cost, so the residual row is ``sqrt(w) * (f - target)``.  Select
    ``weight_semantics="residual"`` when ``w`` should multiply the residual
    itself.  ``loss`` must be a traceable ``(state, runtime) -> scalar``
    callable.

    ``derivative_method="implicit"`` computes exact derivatives of the
    converged fixed-boundary equilibrium by implicit differentiation and
    requires traceable objectives.  ``"finite_difference"`` also accepts
    opaque host objectives and uses independent equilibrium re-solves;
    ``workers=None`` selects the automatic host-worker count.  Users with
    complete x-level derivatives can use :meth:`FunctionProblem.from_functions`.

    ``implicit_jacobian_method="auto"`` is the beginner-facing default: it
    selects one reverse adjoint for a scalar residual and an amortized
    block-tridiagonal factorization for vector residuals. Rows requiring
    reverse-mode differentiation (JAX custom VJP) use the reverse adjoint
    even in a vector objective. Advanced choices
    are ``"block_tridiagonal"``, ``"forward_gmres"``, and
    ``"reverse_adjoint"``; the names describe how the exact implicit
    Jacobian is assembled.  An uncertified automatic response is recomputed
    by reverse adjoint.  Forced host methods raise
    :class:`AdjointSolveError`; transformable JAX methods use the same reverse
    fallback because Python exceptions cannot be raised reliably under jit.

    ``jacobian_batch_size="auto"`` is the default: it sizes the batch of
    probe rows the block system assembles at once from the available
    memory.  The width acts on that probe assembly, not on the response
    columns, which is why it is where the cost is: a warm QI Jacobian
    measures 3.0-3.9 s at ``1`` against 0.83 s at ``"auto"`` and 0.56 s at
    ``None`` (full width), for a Jacobian that agrees to 6e-11 across every
    width from ``(1, 1)`` to ``(150, 150)`` and to 4e-12 end to end against
    a problem rebuilt at ``None``.  ``1`` is the serial ``lax.map`` and is
    the setting to fall back to when peak memory, not throughput, is the
    binding constraint; ``None`` is the widest and the most memory-hungry.
    This public name maps to the compatibility drivers' established
    ``jac_chunk_size`` implementation.

    Set ``progress=True`` to report elapsed-time heartbeats while validating
    the seed equilibrium and building resolution-dependent solver data.
    :meth:`VmecProblem.compile_residual_and_jacobian` or
    :meth:`VmecProblem.compile_value_and_gradient` provides the same
    visibility for the first derivative evaluation after this factory returns.

    The returned object contains no optimization algorithm.  Pass
    :meth:`VmecProblem.residual` / :meth:`VmecProblem.residual_jac` to a
    nonlinear least-squares package, or :meth:`VmecProblem.value_and_grad` to
    any scalar gradient optimizer.

    ``forward_ftol`` and ``forward_max_iterations`` override the final VMEC
    solve stage for either derivative method.  ``max_fsq_ratio`` controls how
    close an iteration-limited trial must be to that tolerance before VMEX
    differentiates it.  The default accepts ``FSQ / forward_ftol <= 1e2``.

    The implicit adjoint assumes ``F = 0`` and carries an error of order
    ``norm(F)`` at a trial that is not a root, so a permissive bar lets a line
    search move the design somewhere the solver cannot resolve at all.  The previous default,
    ``1e6``, differentiated trials whose residual was 1e-6 against a 1e-12
    deck; on the finite-beta single stage that walk ended with no converged
    equilibrium at any of ns = 31, 51 or 101 (#361).  Raise it only with a
    reason, and read ``fsq_ratio`` from ``problem.evaluate(x).diagnostics``
    when you do.

    ``adjoint_tol`` is a relative Krylov tolerance with a certified true
    residual check; ``adjoint_maxiter`` is the restart budget.

    ``refine_tol`` is the frozen fixed-point residual required before
    implicit differentiation. The default preserves strict gradients;
    ``numpy.inf`` explicitly disables refinement.

    ``probe_workers`` is the number of threads that split the colored forward-mode probes
    of each block factorization, the dominant cost of a residual evaluation on a CPU (one
    XLA:CPU program does not use more than a few cores).  ``None`` takes the CPU count,
    at most 8, on a CPU device and one program on an accelerator; ``1`` keeps one
    program.  The factors are the same to round-off.

    ``restart_from`` seeds the first equilibrium from a previous WOUT,
    :class:`Equilibrium`, or solver result.  This is useful when a continuation
    stage changes ``mpol``, ``ntor``, or radial resolution: trial hot restarts
    then continue from the remapped converged state instead of a cold axis
    guess.
    """
    if (objective_terms is None) == (loss is None):
        raise ValueError("provide exactly one of objective_terms or loss")
    inp = _with_forward_controls(inp, forward_ftol, forward_max_iterations)
    initial_state = None
    if restart_from is not None:
        from .restart import restart_state
        initial_state = restart_state(_restart_source(restart_from, inp), inp)
    if derivative_method == "finite_difference":
        problem = _make_finite_difference_problem(
            inp,
            objective_terms=list(objective_terms or ()),
            loss=loss,
            max_mode=_mode_cap(max_mode),
            vary_major_radius=bool(vary_major_radius),
            x0=x0,
            current_dofs=current_dofs,
            weight_semantics=weight_semantics,
            fd_method=fd_method,
            fd_rel_step=fd_rel_step,
            workers=workers,
            bounds=bounds,
            use_ess=use_ess,
            ess_alpha=ess_alpha,
            solve_kwargs=dict(solve_kwargs or {}),
            initial_state=initial_state,
            device=device,
            problem_class=problem_class,
        )
        problem.metadata["forward_ftol"] = float(np.asarray(inp.ftol_array).ravel()[-1])
        problem.metadata["forward_max_iterations"] = int(np.asarray(inp.niter_array).ravel()[-1])
        return problem
    if derivative_method != "implicit":
        raise ValueError(
            "derivative_method must be 'implicit' (exact converged-equilibrium "
            "derivatives) or 'finite_difference' (independent equilibrium "
            "re-solves); "
            "use FunctionProblem.from_functions for supplied x-level derivatives"
        )
    if not (
        jacobian_batch_size in ("auto", None)
        or (
            isinstance(jacobian_batch_size, int)
            and not isinstance(jacobian_batch_size, bool)
            and jacobian_batch_size > 0
        )
    ):
        raise ValueError(
            "jacobian_batch_size must be 'auto', None, or a positive integer; "
            f"got {jacobian_batch_size!r}"
        )
    try:
        jac_solver = _IMPLICIT_JACOBIAN_METHODS[implicit_jacobian_method]
    except KeyError as exc:
        choices = ", ".join(repr(name) for name in _IMPLICIT_JACOBIAN_METHODS)
        raise ValueError(
            f"implicit_jacobian_method must be one of {choices}; "
            f"got {implicit_jacobian_method!r}"
        ) from exc
    max_mode = _mode_cap(max_mode)
    dofs = _Dofs(inp, max_mode, vary_major_radius, current_dofs)
    scales = dofs.ess_scales(ess_alpha) if use_ess else None
    problem = _run_with_progress(
        lambda: _least_squares_implicit(
            list(objective_terms or ()),
            inp,
            max_mode=max_mode,
            vary_major_radius=bool(vary_major_radius),
            x0=x0,
            current_dofs=current_dofs,
            evaluation_progress=evaluation_progress,
            jac_chunk_size=jacobian_batch_size,
            jac_solver=jac_solver,
            adjoint_tol=adjoint_tol,
            jacobian_adjoint_tol=jacobian_adjoint_tol,
            jacobian_adjoint_maxiter=jacobian_adjoint_maxiter,
            adjoint_maxiter=adjoint_maxiter,
            max_fsq_ratio=max_fsq_ratio,
            refine_tol=refine_tol, probe_workers=probe_workers,
            warm_start=(warm_start if hot_restart else None),
            solve_kwargs=dict(solve_kwargs or {}),
            initial_state=initial_state,
            device=device,
            return_problem=True,
            problem_class=problem_class,
            weight_semantics=weight_semantics,
            scalar_objective=loss,
            problem_bounds=bounds,
            problem_scales=scales,
        ),
        action="Building VMEX problem",
        complete="VMEX problem ready",
        progress=progress,
        report_interval=report_interval,
        stream=progress_stream,
    )
    problem.metadata["implicit_jacobian_method"] = implicit_jacobian_method
    problem.metadata["implicit_jacobian_description"] = (
        _IMPLICIT_JACOBIAN_DESCRIPTIONS[implicit_jacobian_method]
    )
    problem.metadata["input_resolution"] = {
        "mpol": int(inp.mpol),
        "ntor": int(inp.ntor),
        "ntheta": int(inp.ntheta),
        "nzeta": int(inp.nzeta),
    }
    problem.metadata["jacobian_batch_size"] = jacobian_batch_size
    problem.metadata["forward_ftol"] = float(np.asarray(inp.ftol_array).ravel()[-1])
    problem.metadata["forward_max_iterations"] = int(np.asarray(inp.niter_array).ravel()[-1])
    problem.metadata["max_fsq_ratio"] = float(max_fsq_ratio)
    problem.metadata["refine_tol"] = float(refine_tol)
    return problem


def _mode_cap(max_mode: Any) -> int | tuple[int, int]:
    """One stage's ``max_mode``: an int, or an ``(m_max, n_max)`` pair."""
    return tuple(int(v) for v in max_mode) if np.ndim(max_mode) else int(max_mode)


def _max_mode_schedule(max_mode: int | Sequence[int]) -> list[int]:
    """``max_mode`` as a list of stage values."""
    return [int(max_mode)] if np.isscalar(max_mode) else [int(m) for m in max_mode]


def _run_stages(solve: Callable, inp: VmecInput, modes: list[int], x0) -> Any:
    """Chain ``solve(stage_input, mode)`` along an increasing ``max_mode`` schedule.

    Each stage starts from the previous stage's optimized input; the last
    result gains ``stage_results``.
    """
    if x0 is not None:
        raise ValueError("x0 cannot be combined with a max_mode schedule")
    results, current = [], inp
    for mode in modes:
        results.append(solve(current, mode))
        current = results[-1].input
    results[-1].stage_results = results
    return results[-1]


def least_squares(
    objective_terms: Sequence[tuple[Callable, float, Any]],
    inp: VmecInput,
    *,
    max_mode: int | Sequence[int] = 1,
    vary_major_radius: bool = False,
    x0: np.ndarray | None = None,
    current_dofs: int | None = None,
    jac: str | None = None,
    jac_chunk_size: int | str | None = "auto",
    jac_solver: str = "auto",
    adjoint_tol: float = 1e-6,
    jacobian_adjoint_tol: float = 1e-4,
    jacobian_adjoint_maxiter: int = 10,
    adjoint_maxiter: int = 300,
    max_fsq_ratio: float = 1.0e2,
    refine_tol: float = 1.0e-10,
    probe_workers: int | None = None,
    forward_ftol: float | None = None,
    forward_max_iterations: int | None = None,
    hot_restart: bool = True,
    warm_start: str | None = "perturbation",
    use_ess: bool = False,
    ess_alpha: float = 1.2,
    device: Any = AUTO,
    solve_kwargs: dict | None = None,
    verbose: int = 0,
    **scipy_kwargs,
):
    """Boundary-shape least squares: simsopt's ``least_squares_serial_solve``.

    ``objective_terms`` is a list of ``(fun, target, weight)``: each ``fun``
    maps a converged :class:`Equilibrium` (or, for two-positional-argument
    callables, its ``(state, runtime)`` pair) to a scalar or residual vector,
    and contributes ``weight * (fun(eq) - target)`` rows to the stacked
    residual, i.e. ``cost = 1/2 sum_i w_i^2 (f_i - t_i)^2`` (scipy's 1/2
    convention).  Decision variables are the boundary Fourier coefficients
    up to ``max_mode`` (:func:`pack_boundary`; ``RBC(0,0)`` fixed).  Trial
    boundaries whose solve fails return a large finite residual so the trust
    region backs off instead of crashing.  Staged campaigns with different
    objectives are just successive calls, each seeded with the previous
    call's ``result.input``.

    ``current_dofs = k`` frees the current profile: the first
    ``k`` ``AC`` coefficients, or the first ``k`` ``AC_AUX_F`` values for a
    spline profile, plus ``CURTOR``.  For an ``n``-knot spline, use
    ``current_dofs=n-1``: the remaining fixed ordinate removes the profile's
    overall-scale null direction because ``CURTOR`` already sets that scale.
    The values are scaled by their frozen
    seed magnitude so the trust region sees O(1) numbers.  Requires
    ``ncurr = 1``; :func:`resample_current_profile` changes spline resolution
    between continuation stages without changing the represented ``I(s)``.
    Both gradient
    modes support it (finite differences re-solve per current dof;
    ``jac="implicit"`` adds ``k + 1`` one-hot tangent rows through
    ``ImplicitParams.ac`` or ``ac_aux_f`` and ``curtor``).  VMEC normalizes the AC profile by
    its own edge integral (only the *shape* of ``I'`` matters; ``CURTOR``
    sets the amplitude).  This is the dof set of
    :class:`vmex.core.bootstrap.RedlBootstrapMismatch`.

    ``max_mode`` may be a single int or an increasing schedule (e.g.
    ``(1, 2, 3)``): each continuation stage optimizes the enlarged dof set
    starting from the previous stage's boundary.  Trial solves are cheap by
    construction: runtimes with the same
    :class:`~vmex.core.fourier.Resolution` are structural pytrees, so one
    XLA executable is reused across all boundary trials (only the first
    solve of a stage compiles).  ``device`` is forwarded to the solver
    (``"auto"`` applies :mod:`vmex.core.device`'s policy; ``None`` follows
    JAX placement).  ``use_ess`` enables Exponential Spectral Scaling of the
    trust region (:func:`_ess_scale`, ``ess_alpha``).

    ``jac=None`` (default) uses scipy ``"2-point"`` finite differences.
    ``jac="implicit"`` computes the exact residual Jacobian by forward
    implicit differentiation (module docstring): one hot-restarted forward
    solve per trial boundary and one preconditioned GMRES per boundary dof
    instead of one full equilibrium solve per dof.  Every term must be
    traceable in ``(state, runtime)`` (vector terms expose
    ``residuals_state``; wout-engine terms like :func:`d_merc` /
    :func:`l_grad_b` / the Boozer QI residual need ``jac=None``, use the
    traceable :func:`mercier_stability_residual` / :func:`l_grad_b_state`
    instead).  Symmetric and ``lasym`` boundaries are both supported.
    The knobs below are inert for ``jac=None``.

    ``jac_chunk_size`` chunks the per-dof Jacobian columns via
    :func:`solvax.chunk_map`: ``"auto"`` (default) caps SOLVAX's
    device-aware width by a conservative square-root policy, so an
    accelerator memory report cannot expand the full probe batch; an ``int``
    fixes that many dofs at a time; ``None`` forces one wide batch. Automatic
    widths prefer a nearby divisor to avoid compiling a separate tail. Column
    blocks are mathematically independent, so the assembled Jacobian is
    identical across chunk sizes to float64 round-off.

    ``jac_solver`` selects the implicit-Jacobian direction.  ``"auto"``
    (default) uses one matrix-free reverse solve for a scalar residual and
    the ``"block"`` path otherwise.  ``"reverse"`` requests one reverse
    solve per residual row.  ``"block"`` amortizes one block-tridiagonal
    factorization of the *raw* force Jacobian. Whose radial coupling is
    exactly nearest-neighbor, so ns dense ``(3*mn, 3*mn)`` blocks assembled
    by chunked three-surface VJPs capture it completely at a cost independent
    of the dof count, then backsolves every dof right-hand side
    (:func:`solvax.block_thomas_factor` / :func:`solvax.block_thomas_solve`)
    and certifies each column with a warm-started GMRES pass against the
    preconditioned system (same ``adjoint_tol`` and configured iteration
    budget; columns already at tolerance cost one matvec).  ``"gmres"`` is
    the per-dof-column fallback
    if the block path misbehaves on an exotic configuration; both produce
    the same Jacobian to solver tolerance.  An uncertified automatic response
    is recomputed by reverse adjoint.  Forced host methods raise
    :class:`AdjointSolveError`; transformable JAX methods fall back to reverse
    so no compiled public path returns an uncertified matrix.

    ``jacobian_adjoint_tol`` and ``jacobian_adjoint_maxiter`` set the
    certificate of the Jacobian columns (relative tolerance and restart
    budget of the warm-started GMRES pass).
    ``adjoint_tol`` and ``adjoint_maxiter`` control the certified linear
    response solves.  All public optimization paths allow 300 restarts by
    default so QI derivatives cannot fail merely because of the former
    hard-coded 30-restart cap.  Easier problems normally stop far earlier.

    ``hot_restart`` seeds each trial solve from the previous converged state
    (both modes; in implicit mode via the per-config host-solve cache).
    ``warm_start`` (``jac="implicit"`` only) refines that seed.
    ``"perturbation"`` (default) seeds each trial with the DESC-style
    first-order prediction ``x_ref + sum_j (dx)_j dz_j`` (arXiv:2203.15927
    ``eq.perturb`` before ``eq.solve``): the per-dof state responses are
    exactly the columns the implicit Jacobian already solves, so the
    linearization is stashed at each ``jac(x_ref)`` call for free.
    ``"state"`` is the plain hot restart; ``None`` disables warm starting.
    All three converge to the same fixed points, only the inner iteration
    count changes, and a missing or mismatched seed falls back through the
    perturbation -> state -> cold ladder. ``hot_restart=False`` forces
    ``warm_start=None``.

    Remaining keywords go to :func:`scipy.optimize.least_squares` (e.g.
    ``max_nfev``, ``ftol``, ``xtol``, ``diff_step``).

    Returns the scipy ``OptimizeResult`` of the final stage with extra
    attributes: ``input`` (optimized :class:`VmecInput`), ``equilibrium``
    (last successfully solved :class:`Equilibrium`), ``stage_results``
    (per-``max_mode`` results for schedules) and, in implicit mode,
    ``solve_stats`` (cumulative solve, refinement, Jacobian and adjoint
    counters of the stage's configuration, see ``implicit._SOLVE_STATS``).
    """
    import scipy.optimize

    inp = _with_forward_controls(inp, forward_ftol, forward_max_iterations)

    modes = _max_mode_schedule(max_mode)
    if len(modes) > 1:
        return _run_stages(lambda current, mode: least_squares(
            objective_terms, current, max_mode=mode,
            vary_major_radius=vary_major_radius,
            current_dofs=current_dofs, jac=jac,
            jac_chunk_size=jac_chunk_size, jac_solver=jac_solver,
            adjoint_tol=adjoint_tol, adjoint_maxiter=adjoint_maxiter,
            jacobian_adjoint_tol=jacobian_adjoint_tol,
            jacobian_adjoint_maxiter=jacobian_adjoint_maxiter,
            max_fsq_ratio=max_fsq_ratio, refine_tol=refine_tol, probe_workers=probe_workers,
            hot_restart=hot_restart,
            warm_start=warm_start, use_ess=use_ess,
            ess_alpha=ess_alpha, device=device, solve_kwargs=solve_kwargs,
            verbose=verbose, **scipy_kwargs), inp, modes, x0)
    max_mode = modes[0]
    dofs = _Dofs(inp, max_mode, vary_major_radius, current_dofs)

    if jac == "implicit":
        if use_ess:
            scipy_kwargs.setdefault("x_scale", dofs.ess_scales(ess_alpha))
        return _least_squares_implicit(
            objective_terms, inp, max_mode=max_mode, x0=x0,
            vary_major_radius=vary_major_radius,
            current_dofs=current_dofs,
            jac_chunk_size=jac_chunk_size, jac_solver=jac_solver,
            adjoint_tol=adjoint_tol, adjoint_maxiter=adjoint_maxiter,
            jacobian_adjoint_tol=jacobian_adjoint_tol,
            jacobian_adjoint_maxiter=jacobian_adjoint_maxiter,
            max_fsq_ratio=max_fsq_ratio, refine_tol=refine_tol, probe_workers=probe_workers,
            warm_start=(warm_start if hot_restart else None),
            solve_kwargs=dict(solve_kwargs or {}),
            device=device, verbose=verbose, **scipy_kwargs)
    if jac is not None:
        raise ValueError(f"jac must be None or 'implicit', got {jac!r}")

    solve_kwargs = dict(solve_kwargs or {})
    solve_kwargs.setdefault("device", device)
    if use_ess:
        scipy_kwargs.setdefault("x_scale", dofs.ess_scales(ess_alpha))
    if x0 is None:
        x0 = dofs.pack()

    state_holder: dict[str, Any] = {
        "hot": None,
        "eq": None,
        "nres": None,
        "failed_trials": 0,
    }
    single_stage = int(np.asarray(inp.ns_array).size) == 1

    def fun(x: np.ndarray) -> np.ndarray:
        trial = dofs.unpack(np.asarray(x, dtype=float))
        try:
            seed = state_holder["hot"] if (hot_restart and single_stage) else None
            eq = solve_equilibrium(trial, initial_state=seed, **solve_kwargs)
            parts = [w * _gap(_call_term(f, eq), t) for (f, t, w) in objective_terms]
            residual = np.concatenate(parts)
        except Exception as error:  # zero-crash policy: penalize a failed solve, don't die
            # the very first evaluation must succeed (sizes scipy's residual)
            if state_holder["nres"] is None or out_of_memory(error):
                raise
            state_holder["failed_trials"] += 1
            return np.full((state_holder["nres"],), 1.0e6)
        if not np.all(np.isfinite(residual)):
            residual = np.where(np.isfinite(residual), residual, 1.0e6)
        state_holder["hot"] = eq.state
        state_holder["eq"] = eq
        state_holder["nres"] = residual.size
        return residual

    result = scipy.optimize.least_squares(fun, np.asarray(x0, dtype=float),
                                          jac="2-point",
                                          verbose=(2 if verbose else 0),
                                          **scipy_kwargs)
    result.input = dofs.unpack(result.x)
    result.equilibrium = state_holder["eq"]
    result.failed_trials = state_holder["failed_trials"]
    return result


def minimize(
    objective_terms: Sequence[tuple[Callable, float, Any]],
    inp: VmecInput,
    *,
    max_mode: int | Sequence[int] = 1,
    vary_major_radius: bool = False,
    x0: np.ndarray | None = None,
    current_dofs: int | None = None,
    hot_restart: bool = True,
    device: Any = AUTO,
    solve_kwargs: dict | None = None,
    verbose: int = 0,
    method: str = "L-BFGS-B",
    adjoint_tol: float = 1e-6,
    adjoint_maxiter: int = 300,
    max_fsq_ratio: float = 1.0e2,
    refine_tol: float = 1.0e-10,
    probe_workers: int | None = None,
    forward_ftol: float | None = None,
    forward_max_iterations: int | None = None,
    **scipy_kwargs,
):
    """Minimize the scalarized residual norm with one adjoint per gradient.

    The objective is exactly ``0.5 * sum(rows**2)``, with ``rows`` defined by
    :func:`least_squares`.  Unlike Gauss--Newton least squares, a reverse
    gradient of this scalar needs one matrix-free implicit adjoint and never
    forms the vector residual Jacobian or its dense radial block factors.
    This is the bounded-storage path for profile objectives such as ``DMerc``,
    ``jdotb``, and Glasser ``D_R``.  It changes the optimization algorithm,
    not the objective or its unconstrained minimizers, and is therefore
    opt-in; :func:`least_squares` retains all existing defaults.

    ``method`` and remaining keywords are passed to
    :func:`scipy.optimize.minimize` (default ``"L-BFGS-B"``; use ``bounds=``
    and ``options={"maxiter": ...}`` in the usual scipy form).  All objective
    terms must support ``jac="implicit"`` as documented by
    :func:`least_squares`.  Plain state hot restarts are used because the
    first-order perturbation warm start requires the forward state-response
    columns that this lower-storage path deliberately avoids.

    ``adjoint_tol`` / ``adjoint_maxiter`` are exposed explicitly.  Their
    defaults are certified on the QI, QS, ``L_grad_B``, ``DMerc`` and ``D_R``
    objective lanes; an unconverged adjoint is never returned as a gradient.
    """
    inp = _with_forward_controls(inp, forward_ftol, forward_max_iterations)
    modes = _max_mode_schedule(max_mode)
    if len(modes) > 1:
        return _run_stages(lambda current, mode: minimize(
            objective_terms, current, max_mode=mode,
            vary_major_radius=vary_major_radius,
            current_dofs=current_dofs, hot_restart=hot_restart,
            device=device, solve_kwargs=solve_kwargs, verbose=verbose,
            method=method, adjoint_tol=adjoint_tol,
            adjoint_maxiter=adjoint_maxiter, max_fsq_ratio=max_fsq_ratio,
            refine_tol=refine_tol, **scipy_kwargs), inp, modes, x0)
    return _least_squares_implicit(
        objective_terms, inp, max_mode=modes[0], x0=x0,
        vary_major_radius=vary_major_radius,
        current_dofs=current_dofs, jac_solver="reverse",
        warm_start=("state" if hot_restart else None),
        adjoint_tol=adjoint_tol, adjoint_maxiter=adjoint_maxiter,
        max_fsq_ratio=max_fsq_ratio, refine_tol=refine_tol, probe_workers=probe_workers,
        solve_kwargs=dict(solve_kwargs or {}), device=device, verbose=verbose,
        minimize_method=method, **scipy_kwargs)


# ---------------------------------------------------------------------------
# Implicit-gradient mode (vmex.core.implicit wiring)
# ---------------------------------------------------------------------------


def _traceable_term(fun: Callable) -> Callable:
    """Objective callable -> traceable ``(state, runtime)`` function.

    Terms exposing ``residuals_state`` (:class:`QuasisymmetryRatioResidual`
    instances or their bound ``J``/``residuals`` methods) contribute their
    full traceable pointwise residual vector, same least-squares cost as
    the finite-difference stacked residuals (internal-grid sampling instead
    of the 63x64 wout grid), same Gauss-Newton geometry.
    Two-positional-argument callables (the scalar targets) are used as-is.
    Anything else (wout-table objectives. Host NumPy) is rejected with a
    pointer to ``jac=None``.
    """
    owner = getattr(fun, "__self__", fun)
    if hasattr(owner, "residuals_state"):
        return owner.residuals_state
    if _accepts_state_runtime(fun):
        return fun
    raise ValueError(
        f"objective term {fun!r} is not implicit-differentiable: jac='implicit' "
        "needs traceable (state, runtime) callables or a residuals_state method. "
        "Wout-engine terms (d_merc, l_grad_b, the Boozer QI residual) run on "
        "host NumPy — use jac=None (finite differences) for those, or the "
        "traceable d_merc_state / mercier_stability_residual and "
        "l_grad_b_state alternatives.")


def _traceable_scalar_loss(fun: Callable) -> Callable:
    """Scalar ``loss`` callable -> the same callable, validated as traceable.

    The ``loss=`` lane honors the passed callable literally: a bound scalar
    method such as ``QuasisymmetryRatioResidual.total_state`` is used exactly
    as given, never swapped for its owner's vector ``residuals_state``, that
    substitution belongs to the objective-tuple lane of
    :func:`_traceable_term`, where residual rows are the desired shape.
    """
    if _accepts_state_runtime(fun):
        return fun
    raise ValueError(
        f"loss {fun!r} is not implicit-differentiable: loss= needs a traceable "
        "(state, runtime) -> scalar callable, e.g. an objective's total_state "
        "method or a lambda composing such callables. Wout-engine callables "
        "(J, residuals, d_merc, ...) run on host NumPy — use "
        "derivative_method='finite_difference' for those.")


def residuals_from_tuples(
    state: SpectralState,
    runtime: SolverRuntime,
    objective_terms: Sequence[tuple[Callable, float, Any]],
    *,
    weight_semantics: str = "cost",
) -> jnp.ndarray:
    """Stack traceable ``(function, target, weight)`` objective rows.

    With the default ``weight_semantics="cost"``, each tuple contributes
    ``sqrt(weight) * (function(state, runtime) - target)`` so the usual scalar
    objective is simply ``0.5 * residuals @ residuals``.  This small public
    building block is useful when a user owns the equilibrium map, such as a
    differentiable free-boundary solve, and wants to pass the resulting value
    and gradient to SciPy, JAXopt, Optax, or a custom optimizer directly.
    """
    if weight_semantics not in ("cost", "residual"):
        raise ValueError("weight_semantics must be 'cost' or 'residual'")
    rows = []
    for function, target, weight in objective_terms:
        scale = _least_squares_weight(weight, weight_semantics)
        traceable = _traceable_term(function)
        rows.append(jnp.atleast_1d(
            jnp.asarray(scale) * _gap(jnp.asarray(traceable(state, runtime)), target)
        ).ravel())
    if not rows:
        raise ValueError("provide at least one objective tuple")
    return jnp.concatenate(rows)


#: Bounded per-process registry of the per-problem jitted callables built by
#: :func:`_least_squares_implicit`, keyed on the construction content their
#: closures bake in (the ``implicit._canonical_config`` precedent one level
#: up: ``jax.jit`` caches per function OBJECT, so the fresh closures this
#: factory mints re-traced every graph on repeated problem construction in
#: one process).  Entries hold the jitted callables, whose closures keep the
#: keyed term/loss callables alive — identity keys therefore cannot be
#: recycled while their entry lives.  Eviction only costs a later retrace,
#: never correctness.
_PROBLEM_JIT_CACHE: "collections.OrderedDict[tuple, dict[str, Any]]" = (
    collections.OrderedDict()
)
_PROBLEM_JIT_CACHE_MAX = 8


def _problem_callable_token(fun: Callable) -> tuple:
    """Hashable identity token of one user term/loss callable.

    Bound methods are minted fresh on every attribute access, so their own
    ``id`` never repeats across constructions; token the OWNER instance
    instead (the cached closures hold the owner via the wrapped term, so the
    id stays valid).  Plain callables are tokened (and kept alive) by
    identity.  Limitation (documented on the public factories): equal-content
    but distinct callables (fresh lambdas per construction) lawfully miss,
    and owners are assumed frozen after construction, matching the repo-wide
    frozen-input convention.
    """
    owner = getattr(fun, "__self__", None)
    if owner is not None:
        return ("bound", id(owner), type(owner).__qualname__,
                fun.__func__.__qualname__)
    return ("callable", id(fun), getattr(fun, "__qualname__", repr(fun)))


def _problem_jit(cache_key: tuple, slot: str, build: Callable):
    """One shared jitted callable per ``(problem content, slot)``.

    ``build`` runs at most once per live cache entry; a hit returns the
    earlier construction's jitted callable, whose closures are content-equal
    by construction of the key (same canonical config identity, term
    identities/targets/weights, dof layout, seed point, and Jacobian
    routing), so tracing and executables are shared instead of rebuilt.
    """
    entry = _PROBLEM_JIT_CACHE.get(cache_key)
    if entry is None:
        entry = {}
        _PROBLEM_JIT_CACHE[cache_key] = entry
    else:
        _PROBLEM_JIT_CACHE.move_to_end(cache_key)
    if slot not in entry:
        entry[slot] = build()
    while len(_PROBLEM_JIT_CACHE) > _PROBLEM_JIT_CACHE_MAX:
        _PROBLEM_JIT_CACHE.popitem(last=False)
    return entry[slot]


def _require_certified_seed(memo, ftol: float, ratio: float) -> None:
    """Refuse a seed whose solve would be scored as the failed-trial penalty."""
    if memo is None:
        return
    result = memo[1]
    fsq = float(result.fsqr) + float(result.fsqz) + float(result.fsql)
    if bool(result.converged) or (np.isfinite(fsq) and fsq <= ratio * ftol):
        return
    raise VmecConvergenceError(
        f"the seed equilibrium did not converge (fsq={fsq:.3e}, "
        f"ftol={ftol:.1e}, accepted up to {ratio:g} x ftol); every "
        "optimizer stage started here would sit at the failed-solve penalty",
        hint="re-seed from a converged boundary, or raise "
             "forward_max_iterations / lower the resolution",
        fsq=(float(result.fsqr), float(result.fsqz), float(result.fsql)),
        ftol=float(ftol))


def _least_squares_implicit(
    objective_terms: Sequence[tuple[Callable, float, Any]],
    inp: VmecInput,
    *,
    max_mode: int | tuple[int, int],
    vary_major_radius: bool = False,
    x0: np.ndarray | None,
    current_dofs: int | None = None,
    evaluation_progress: bool = False,
    jac_chunk_size: int | str | None = "auto",
    jac_solver: str = "auto",
    adjoint_tol: float = 1e-6,
    jacobian_adjoint_tol: float = 1e-4,
    jacobian_adjoint_maxiter: int = 10,
    adjoint_maxiter: int = 300,
    max_fsq_ratio: float = 1.0e2,
    refine_tol: float = 1.0e-10,
    probe_workers: int | None = None,
    warm_start: str | None = "perturbation",
    solve_kwargs: dict,
    device: Any = AUTO,
    verbose: int = 0,
    minimize_method: str | None = None,
    return_problem: bool = False,
    problem_class: type[VmecProblem] = VmecProblem,
    weight_semantics: str = "residual",
    scalar_objective: Callable | None = None,
    problem_bounds: Any = None,
    problem_scales: np.ndarray | None = None,
    initial_state: SpectralState | None = None,
    **scipy_kwargs,
):
    """Single-stage boundary least squares with implicit-gradient Jacobians.

    ``fun`` maps the dof vector through the traceable boundary update ->
    :func:`~vmex.core.implicit.solve_implicit` (host solver behind
    ``pure_callback``, warm-started per ``warm_start``, see
    :func:`least_squares`) ->
    :func:`~vmex.core.implicit.runtime_from_params` -> the stacked
    objective rows: one warm host solve per trial ``x``.  ``jac`` computes
    the exact residual Jacobian by *forward* implicit differentiation:
    with one reverse adjoint for a scalar residual (``jac_solver="auto"``);
    vector residuals use one amortized block-tridiagonal factorization
    (``jacobian_rows_block``), while ``jac_solver="gmres"`` keeps the
    per-boundary-dof fallback. All paths retain the full pointwise
    Gauss-Newton residual geometry and are jit-compiled once per stage.

    The residual and Jacobian graphs run on the device chosen by
    :func:`vmex.core.device.resolve_implicit_device`: the GPU when it is the
    default backend and the block Jacobian is used, else the CPU, where the
    per-dof vmapped adjoint GMRES is far faster than the launch-bound,
    dof-count-scaling GPU compile; an explicit ``device=`` overrides
    this.  The forward equilibrium callback uses the
    solver's independent automatic per-stage placement policy.

    Repeated construction with identical content reuses the earlier
    problem's jitted residual/Jacobian callables (``_PROBLEM_JIT_CACHE``,
    bounded at 8).  User term/loss callables are keyed by IDENTITY (bound
    methods by their owner instance): pass the same callable objects to hit
    the cache (freshly minted lambdas per construction lawfully rebuild)
    and treat term owners as frozen after construction, matching the
    repo-wide frozen-input convention.
    """
    import scipy.optimize

    from . import implicit as imp
    from .device import commit_to_single_device, resolve_implicit_device

    # ``jac=None`` forwards the complete ``solve_kwargs`` dictionary to
    # ``solve_equilibrium``.  The implicit lane has a static solver config
    # built from the input deck, so the three multigrid ladder controls
    # (``ns_array``, ``ftol_array``, ``niter_array``) are written into the
    # immutable input before constructing the config; ``_host_solve`` then uses exactly the
    # same ladder as the finite-difference lane.  ``device`` is intentionally
    # left to the public implicit ``device`` argument, since it controls the
    # traced residual/Jacobian placement as well as the host callback.
    solve_kwargs = dict(solve_kwargs or {})
    ladder_fields = {
        name: solve_kwargs.pop(name)
        for name in ("ns_array", "ftol_array", "niter_array")
        if name in solve_kwargs
    }
    if ladder_fields:
        inp = dataclasses.replace(inp, **ladder_fields)

    lasym = bool(inp.lasym)
    # The 4-family traceable map, the dof plumbing below, and the
    # forward+adjoint path are dimension-general; 3D lasym is FD-validated
    # end to end (tests/test_implicit_grad.py).
    if weight_semantics not in ("cost", "residual"):
        raise ValueError("weight_semantics must be 'cost' or 'residual'")
    if scalar_objective is not None and objective_terms:
        raise ValueError("provide objective_terms or scalar_objective, not both")
    terms = []
    for f, t, w in objective_terms:
        weight = _least_squares_weight(w, weight_semantics)
        terms.append((_traceable_term(f), 0.0 if isinstance(t, Band) else float(t), jnp.asarray(weight)))
    bands = tuple(t if isinstance(t, Band) else None for _, t, _ in objective_terms)
    traceable_scalar = (
        None if scalar_objective is None
        else _traceable_scalar_loss(scalar_objective)
    )
    modes = _dof_modes(inp, max_mode)
    nm = len(modes)
    nfam = _n_boundary_families(inp)
    ntor = int(inp.ntor)
    row_idx = np.asarray([n + ntor for (_, n) in modes], dtype=int)
    col_idx = np.asarray([m for (m, _) in modes], dtype=int)
    # Optional AC/CURTOR dof block (spec 6.4): k + 1 trailing dofs, one-hot
    # tangents through ImplicitParams.ac / .curtor (runtime_from_params
    # already traces both).
    dofs = _Dofs(inp, max_mode, vary_major_radius, current_dofs)
    k_cur, ac_scale, nboundary, ndof = dofs.k, dofs.ac_scale, dofs.nboundary, dofs.ndof
    # multigrid=True routes the host solve through solve_multigrid so
    # NITER-exhausted trials are penalized instead of raising (same trial
    # policy as the finite-difference path). Public problem/minimize defaults
    # retain the inexpensive 1e-6 tolerance but allow enough restarts for QI.
    # hot_restart / warm_start semantics: see least_squares.
    if warm_start not in ("perturbation", "state", None):
        raise ValueError(
            "warm_start must be 'perturbation', 'state' or None, "
            f"got {warm_start!r}")
    cfg = imp.make_config(
        inp,
        multigrid=True,
        hot_restart=(warm_start is not None),
        adjoint_tol=adjoint_tol,
        jacobian_adjoint_tol=jacobian_adjoint_tol,
        jacobian_adjoint_maxiter=jacobian_adjoint_maxiter,
        adjoint_maxiter=adjoint_maxiter,
        max_fsq_ratio=max_fsq_ratio,
        refine_tol=refine_tol,
        hot_restart_m0=solve_kwargs.get("hot_restart_m0", "linear"),
    )
    # Pin the residual/Jacobian graphs to the fastest device for this path
    # (the GPU for the block Jacobian when it is the default backend, else the
    # CPU; explicit device= honored; None leaves placement untouched).  The
    # resolved device is ALSO carried in the static config so the host callback, the cached runtime template,
    # and the custom-VJP backward re-enter the same placement context on
    # their own — no outer jax.default_device context needed.
    jac_device = resolve_implicit_device(
        device, cfg.resolution, block_jacobian=jac_solver in ("auto", "block"))
    # Re-canonicalize after the device replace (the implicit.run precedent):
    # a fresh config identity here missed every identity-keyed implicit
    # cache (_template_runtime, the residual lane, _LAST_SOLVE) on repeated
    # problem construction with identical content.
    cfg = imp._canonical_config(dataclasses.replace(
        cfg, device=jac_device, forward_device=imp._requested_cpu(device)))
    imp.set_probe_workers(cfg, probe_workers)
    if initial_state is not None:
        imp._HOT_CACHE[cfg] = initial_state

    def _place(x: np.ndarray) -> jnp.ndarray:
        if jac_device is None:
            return jnp.asarray(x, dtype=jnp.float64)
        return jax.device_put(np.asarray(x, dtype=np.float64), jac_device)

    params0 = imp.params_from_input(inp, device=jac_device)
    imp._template_runtime(cfg)  # host-built template: warm the per-cfg cache
    # eagerly so runtime_from_params stays traceable under jit below
    x0 = np.asarray(dofs.pack() if x0 is None else x0, dtype=float)

    # Structural key of the jitted closures below: the canonical config
    # (structure only, see implicit._canonical_config), the term/loss
    # identities, the dof layout and the Jacobian routing knobs.  The numbers
    # of one problem -- its seed boundary and profiles, seed point, targets,
    # weights and scalar wall -- are the traced argument ``data``, so a
    # problem rebuilt at a new seed point (the next optimizer stage) or with
    # new targets and weights reuses every executable instead of recompiling.
    problem_jit_key = (
        cfg,
        tuple((_problem_callable_token(f_orig), np.shape(w_res), _band_key(t_orig))
              for (f_orig, t_orig, _w), (_f, _t_res, w_res)
              in zip(objective_terms, terms)),
        (None if scalar_objective is None
         else _problem_callable_token(scalar_objective)),
        _mode_cap(max_mode), bool(vary_major_radius),
        None if current_dofs is None else int(current_dofs),
        x0.shape,
        (jac_chunk_size if jac_chunk_size is None
         or isinstance(jac_chunk_size, int) else str(jac_chunk_size)),
        str(jac_solver),
    )

    def params_of(x: jnp.ndarray, data):
        params0 = data["params0"]
        repl = {family: getattr(params0, family).at[row_idx, col_idx].set(x[i * nm:(i + 1) * nm])
                for i, family in enumerate(_BOUNDARY_FAMILIES[:nfam])}
        if vary_major_radius:
            repl["rbc"] = repl["rbc"].at[ntor, 0].set(x[nfam * nm])
        params = dataclasses.replace(params0, **repl)
        if k_cur:
            values = x[nboundary:nboundary + k_cur] * ac_scale
            if _current_uses_spline(inp):
                params = dataclasses.replace(
                    params, ac_aux_f=params0.ac_aux_f.at[:k_cur].set(values),
                    curtor=x[nboundary + k_cur] * _CURTOR_SCALE)
            else:
                params = dataclasses.replace(
                    params, ac=params0.ac.at[:k_cur].set(values),
                    curtor=x[nboundary + k_cur] * _CURTOR_SCALE)
        return params

    # Terms with a host root finder (``roots(state, runtime)``, e.g. DKX's
    # ambipolar bootstrap) get their roots from the host and take them as the
    # traced ``data["roots"]``: the program then holds no io_callback, so JAX's
    # persistent compilation cache keeps it across processes.
    root_owners = [
        owner if traceable_scalar is None and getattr(owner, "ambipolar", False)
        and hasattr(owner, "roots") else None
        for owner in (getattr(f, "__self__", f) for f, _, _ in objective_terms)]

    def term_value(j, f, state, rt, data):
        roots = data.get("roots")
        return f(state, rt) if roots is None or roots[j] is None else f(state, rt, roots[j])

    def term_rows(state, rt, data) -> jnp.ndarray:
        if traceable_scalar is not None:
            return jnp.atleast_1d(jnp.asarray(traceable_scalar(state, rt))).ravel()
        return jnp.concatenate([
            jnp.atleast_1d(w * _gap(jnp.asarray(term_value(j, f, state, rt, data)), band or t)).ravel()
            for j, ((f, _, _), t, w, band)
            in enumerate(zip(terms, data["targets"], data["weights"], bands))])

    problem_data = {
        "params0": params0, "x0": _place(x0),
        "targets": tuple(_place(np.asarray(t)) for _, t, _ in terms),
        "weights": tuple(_place(np.asarray(w)) for _, _, w in terms),
        "wall": _place(np.asarray(1.0)),  # set from the seed cost below
        # Adjoint tolerances are traced, so changing them never recompiles:
        "adjoint_tol": _place(np.asarray(cfg.adjoint_tol)),
        "jac_tol": _place(np.asarray(cfg.jacobian_adjoint_tol)),
    }

    # The initial point is strict: it must solve and define a finite residual
    # shape before any optimizer is entered.  Later trial points use the
    # exception-free status callback below.
    seed_params = params_of(_place(x0), problem_data)
    params0_np = jax.tree.map(lambda a: np.asarray(a, dtype=np.float64), seed_params)
    # ``refine=False``: the preflight validates the seed solve and the
    # residual shape but never differentiates this state, so it does not pay
    # for the fixed-point anchor here.  The first derivative evaluation
    # memo-hits this exact solve and refines then — under the compile
    # heartbeat instead of the silent factory (user-visible startup gap).
    state0_np, mask_np = imp._host_solve_and_mask(cfg, params0_np, refine=False)
    _require_certified_seed(imp._LAST_SOLVE.get(cfg), cfg.ftol, cfg.max_fsq_ratio)
    state0 = jax.tree.map(_place, state0_np)

    roots_memo: dict[str, Any] = {}
    has_roots = any(owner is not None for owner in root_owners)

    def roots_failed() -> bool:
        """Whether the last root search raised: no value or derivative may be built on its rows."""
        return has_roots and not roots_memo

    def with_roots(x, state, data):
        """``data`` plus the host-found roots of every root-finding term at ``(x, state)``."""
        if not has_roots:
            return data
        # The state is part of the key: the seed preflight evaluates x0 on the
        # unrefined state, every later call on the refined one.
        leaves = jax.tree.leaves((np.asarray(x, dtype=float), state))
        key = b"".join(np.asarray(leaf).tobytes() for leaf in leaves)
        if roots_memo.get("key") != key:
            roots_memo.clear()  # empty from here until the search has succeeded
            rt = imp.runtime_from_params(params_of(_place(x), data), cfg)
            roots = tuple(None if owner is None else jax.tree.map(_place, owner.roots(state, rt))
                          for owner in root_owners)
            if not all(np.all(np.isfinite(leaf)) for leaf in jax.tree.leaves(roots)):
                raise FloatingPointError("a host root search returned a root that is not finite")
            roots_memo.update(key=key, roots=roots)
        return {**data, "roots": roots_memo["roots"]}

    def term_blocks(params, state):
        rt = imp.runtime_from_params(params, cfg)
        if traceable_scalar is not None:
            return [term_rows(state, rt, problem_data)]
        return [jnp.atleast_1d(w * _gap(jnp.asarray(f(state, rt)), band or t)).ravel()
                for (f, t, w), band in zip(terms, bands)]

    # Row counts from shapes alone: evaluating the terms eagerly here cost
    # ~200 one-off op compiles; the values come from the jitted rows below.
    # Match _jac_parts: even fixed profiles receive explicit zero tangents
    # in ImplicitParams, which JAX treats as active for a custom VJP.
    sizes, reverse_only = _jacobian_layout(
        term_blocks, seed_params, state0,
        "reverse" if traceable_scalar is not None else jac_solver)
    residual_size = int(sum(sizes))
    if residual_size == 0:
        raise FloatingPointError("non-finite or empty objective at the initial point")
    if traceable_scalar is not None and residual_size != 1:
        raise ValueError(
            f"loss returned {residual_size} values at the initial point; "
            "loss= must return a scalar. Vector residual rows (e.g. a "
            "residuals_state method) belong in objective_terms / "
            "least_squares, or reduce them: "
            "lambda state, runtime: jnp.sum(term.residuals_state(state, runtime)**2).")
    if traceable_scalar is None:
        starts = np.cumsum([0] + sizes)
        term_slices = tuple(
            (_term_name(function), int(starts[j]), int(starts[j + 1]))
            for j, (function, _target, _weight) in enumerate(objective_terms)
        )
    else:
        term_slices = ()
    x_penalty_scale_host = np.maximum(np.abs(x0), 1.0e-2)

    def failure_magnitude(x: jnp.ndarray, data) -> jnp.ndarray:
        x_ref = data["x0"]
        distance = jnp.linalg.norm((x - x_ref) / jnp.maximum(jnp.abs(x_ref), 1.0e-2))
        return jnp.asarray(1.0e6) * (1.0 + distance)

    def failure_jacobian(x: np.ndarray) -> np.ndarray:
        """Exact Jacobian of the fixed-shape failed-trial residual."""
        delta = (np.asarray(x, dtype=float) - x0) / x_penalty_scale_host
        distance = float(np.linalg.norm(delta))
        gradient = (
            np.zeros_like(delta)
            if distance == 0.0
            else 1.0e6 * delta / (distance * x_penalty_scale_host)
        )
        row = gradient / np.sqrt(float(residual_size))
        return np.broadcast_to(row, (residual_size, ndof)).copy()

    # Scalar-lane trial wall.  Any certified value of a descending run stays
    # at or below the seed cost, so a wall of at least ten seed costs is
    # never accepted by a Wolfe line search — while remaining commensurate
    # with the objective scale.  The least-squares 1e6-row magnitude must NOT
    # be reused here: against a ~1e15 cliff the dcsrch interpolation
    # collapses its step to machine zero (measured |dy| ~ 1e-20 on the QI
    # example) instead of backtracking geometrically into the basin.
    def failure_value_and_gradient(x: np.ndarray) -> tuple[float, np.ndarray]:
        """Exact scalar pair of the smooth scalar-lane trial wall.

        ``value = base * (1 + d)**2`` with ``d`` the scaled distance from
        the seed and its exact derivative as the gradient, so a scalar line
        search always sees a consistent, smooth, bounded (value, slope)
        pair at rejected trials, never a stale gradient from a different
        point.  A non-finite or malformed ``x`` gets the flat 1e12 /
        zero-gradient fallback.
        """
        x = np.asarray(x, dtype=float)
        if x.shape != x0.shape:
            return 1.0e12, np.zeros(ndof)
        delta = (x - x0) / x_penalty_scale_host
        distance = float(np.linalg.norm(delta))
        if not np.isfinite(distance):
            return 1.0e12, np.zeros(ndof)
        growth = 1.0 + distance
        gradient = (
            np.zeros(ndof)
            if distance == 0.0
            else (2.0 * scalar_wall_base * growth / distance)
            * delta / x_penalty_scale_host
        )
        return scalar_wall_base * growth ** 2, gradient

    def failure_value_and_gradient_jax(
            x: jnp.ndarray, data) -> tuple[jnp.ndarray, jnp.ndarray]:
        scale = jnp.maximum(jnp.abs(data["x0"]), 1.0e-2)
        delta = (x - data["x0"]) / scale
        distance = jnp.linalg.norm(delta)
        growth = 1.0 + distance
        gradient = jnp.where(
            distance == 0.0,
            jnp.zeros_like(x),
            (2.0 * data["wall"] * growth / distance) * delta / scale,
        )
        return data["wall"] * growth ** 2, gradient

    def certified_trial(x: np.ndarray) -> bool:
        """Whether the memoized solve at ``x`` is a usable fixed point.

        True when the last host solve belongs to this ``x`` and converged, or
        its final ``FSQ / ftol`` is at most ``cfg.max_fsq_ratio``.  Call only
        after evaluating the trial so the memo describes the same point.
        """
        x = np.asarray(x, dtype=float)
        if x.shape != x0.shape:  # malformed input stays on the penalty path
            return False
        if imp._LAST_STATUS_ERROR.get(cfg) is not None:
            return False
        hit = imp._LAST_SOLVE.get(cfg)
        if hit is None:
            return False
        params_np = jax.tree.map(
            lambda a: np.asarray(a, dtype=np.float64),
            params_of(_place(x), problem_data))
        if hit[0] != imp._params_key(params_np):
            return False
        refined = imp._LAST_REFINED.get(cfg)
        if refined is not None and refined[0] == hit[0] and refined[2]:
            return False  # anchor above refine_tol: status 3, no certified Jacobian
        result = hit[1]
        if bool(result.converged):
            return True
        fsq = float(result.fsqr) + float(result.fsqz) + float(result.fsql)
        return bool(np.isfinite(fsq) and fsq <= cfg.max_fsq_ratio * cfg.ftol)

    def rows_at_state(x, state, status, data):
        params = params_of(x, data)
        runtime = imp.runtime_from_params(params, cfg)
        return jax.lax.cond(
            status == 0,
            lambda _: term_rows(state, runtime, data),
            lambda _: jnp.full(
                (residual_size,),
                failure_magnitude(x, data) / jnp.sqrt(float(residual_size)),
                dtype=jnp.float64,
            ),
            operand=None,
        )

    def residual_rows(x: jnp.ndarray, data) -> jnp.ndarray:
        state, status, _, _ = imp.solve_implicit_status(
            params_of(x, data), cfg, data["adjoint_tol"])
        return rows_at_state(x, state, status, data)

    host_rows_jit = _problem_jit(
        problem_jit_key, "host_rows", lambda: jax.jit(rows_at_state))
    initial_rows = np.asarray(jax.device_get(
        host_rows_jit(problem_data["x0"], state0, np.int32(0),
                      with_roots(x0, state0, problem_data))),
        dtype=float)
    if not np.all(np.isfinite(initial_rows)):
        raise FloatingPointError("non-finite or empty objective at the initial point")
    seed_cost = (
        0.5 * float(initial_rows @ initial_rows)
        if traceable_scalar is None
        else float(initial_rows[0])
    )
    scalar_wall_base = max(10.0 * abs(seed_cost), 1.0)
    problem_data["wall"] = _place(np.asarray(scalar_wall_base))
    rows_jit = _problem_jit(
        problem_jit_key, "rows", lambda: jax.jit(residual_rows))

    def scalar_at_state(x, state, status, data):
        params = params_of(x, data)
        runtime = imp.runtime_from_params(params, cfg)
        def accepted(_):
            rows = term_rows(state, runtime, data)
            return 0.5 * jnp.vdot(rows, rows) if traceable_scalar is None else jnp.asarray(traceable_scalar(state, runtime))
        return jax.lax.cond(
            status == 0,
            accepted,
            lambda _: failure_value_and_gradient_jax(x, data)[0],
            operand=None,
        )

    def scalar_loss(x: jnp.ndarray, data) -> jnp.ndarray:
        state, status, _, _ = imp.solve_implicit_status(
            params_of(x, data), cfg, data["adjoint_tol"])
        return scalar_at_state(x, state, status, data)

    host_scalar_jit = _problem_jit(
        problem_jit_key, "host_scalar", lambda: jax.jit(scalar_at_state))
    scalar_loss_jit = _problem_jit(
        problem_jit_key, "scalar_loss", lambda: jax.jit(scalar_loss))
    value_grad_jit = _problem_jit(
        problem_jit_key, "value_grad",
        lambda: jax.jit(jax.value_and_grad(scalar_loss)))

    # The evolved-dof mask was fetched by the strict seed preflight above.
    mask_const = jax.tree.map(_place, mask_np)

    # One-hot dof tangents in ImplicitParams space, stacked over dofs
    # (leading axis ndof) so chunk_map can process them in fixed-size chunks:
    # boundary rbc/zbs (and, for lasym, rbs/zbc) rows first, then the scaled
    # AC/CURTOR rows.
    t_rbc = np.zeros((ndof,) + np.shape(params0.rbc))
    t_zbs = np.zeros((ndof,) + np.shape(params0.zbs))
    t_rbs = np.zeros((ndof,) + np.shape(params0.rbs))
    t_zbc = np.zeros((ndof,) + np.shape(params0.zbc))
    t_ac = np.zeros((ndof,) + np.shape(params0.ac))
    t_ac_aux_f = np.zeros((ndof,) + np.shape(params0.ac_aux_f))
    t_curtor = np.zeros((ndof,))
    for j in range(nm):
        t_rbc[j, row_idx[j], col_idx[j]] = 1.0
        t_zbs[nm + j, row_idx[j], col_idx[j]] = 1.0
        if lasym:
            t_rbs[2 * nm + j, row_idx[j], col_idx[j]] = 1.0
            t_zbc[3 * nm + j, row_idx[j], col_idx[j]] = 1.0
    if vary_major_radius:
        t_rbc[nfam * nm, ntor, 0] = 1.0
    for j in range(k_cur):
        target = t_ac_aux_f if _current_uses_spline(inp) else t_ac
        target[nboundary + j, j] = ac_scale
    if k_cur:
        t_curtor[nboundary + k_cur] = _CURTOR_SCALE
    zerop = jax.tree.map(lambda a: _place(np.zeros(a.shape)), params0)
    if lasym:
        tangent_stack = tuple(map(
            _place, (t_rbc, t_zbs, t_rbs, t_zbc, t_ac, t_ac_aux_f, t_curtor)
        ))
    else:
        tangent_stack = tuple(map(
            _place, (t_rbc, t_zbs, t_ac, t_ac_aux_f, t_curtor)))

    # R17.1 memory knob: chunk_size None == one full-width batch, while an int
    # / "auto" caps peak Jacobian memory at that many dofs at a time.  Route
    # the full-width case through lax.map(batch_size=ndof), not a bare vmap:
    # JAX 0.6.2 mis-transforms the nested iterative implicit solve under the
    # latter (a wrong aspect-ratio column), whereas the full-width lax.map
    # batch agrees with the chunked paths and independent central FD.
    if jac_chunk_size == "auto":
        chunk = _auto_jac_chunk(ndof)
    elif jac_chunk_size is None or isinstance(jac_chunk_size, int):
        chunk = jac_chunk_size
    else:
        raise ValueError(
            "jac_chunk_size must be None, a positive int, or 'auto', "
            f"got {jac_chunk_size!r}")

    def _jac_parts(x: jnp.ndarray, state, data):
        """Shared per-x setup of the implicit-Jacobian maps at solved ``state``.

        At the fixed point, ``dz_j = -(dF/dz)^{-1} dF/dp t_j`` per boundary
        dof tangent ``t_j`` (F's linearization is plain JAX, so forward mode
        is available even though the solve itself is an opaque custom-VJP
        callback), then ``J[:, j] = G_z dz_j + G_p t_j`` with ``G`` the
        residual rows of the assembled state.  Returns the linearized
        operator ``Fz`` plus the per-dof tangent/RHS/column maps shared by
        all Jacobian variants below, and the ``(params, frozen, P, z_star)``
        linearization point (the block variant re-linearizes the *raw*
        residual formulation there).
        """
        params = params_of(x, data)
        frozen = jax.lax.stop_gradient(state)
        P = imp._dof_projector(cfg, mask_const)
        edge = imp._edge_mask(cfg)
        F = imp.residual_fn(cfg, frozen, mask_const)
        z_star = P(frozen)

        def equilibrium(z, prm):
            rt_p = imp.runtime_from_params(prm, cfg)
            return imp._assemble(z, rt_p, frozen, P, edge), rt_p

        def G(z, prm):
            return term_rows(*equilibrium(z, prm), data)

        def Fz(dz):
            return jax.jvp(lambda z: F(z, params), (z_star,), (dz,))[1]

        def tangent_of(tp):
            if lasym:
                return dataclasses.replace(zerop, rbc=tp[0], zbs=tp[1],
                                           rbs=tp[2], zbc=tp[3],
                                           ac=tp[4], ac_aux_f=tp[5],
                                           curtor=tp[6])
            return dataclasses.replace(zerop, rbc=tp[0], zbs=tp[1],
                                       ac=tp[2], ac_aux_f=tp[3],
                                       curtor=tp[4])

        def rhs_of(tp):
            b = jax.jvp(lambda prm: F(z_star, prm), (params,), (tp,))[1]
            return jax.tree.map(jnp.negative, b)

        def column_of(dz, tp):
            return jax.jvp(G, (z_star, params), (P(dz), tp))[1]

        return Fz, tangent_of, rhs_of, column_of, (params, frozen, P, z_star), equilibrium

    # The Jacobian certifies its columns against its own tolerance: a
    # least-squares Jacobian only has to point a trust-region step, while the
    # scalar-gradient lane keeps cfg.adjoint_tol for the quasi-Newton curvature
    # it accumulates.  Passed as a value, never as a replacement config: a
    # second config identity misses the caches keyed on this one and forces a
    # runtime rebuild inside the traced Jacobian.
    certify_maxiter = int(cfg.jacobian_adjoint_maxiter)

    def jacobian_rows(x: jnp.ndarray, state, data, bands=None):
        """Exact residual Jacobian by *forward* implicit differentiation.

        One batched preconditioned GMRES per boundary dof (see
        ``_jac_parts``), far below one forward solve per dof (finite
        differences), while exposing the *full* pointwise Gauss-Newton
        geometry to scipy.  Columns are mathematically independent, so the
        result is identical across chunk sizes to float64 round-off.
        Also returns the per-dof state responses ``dz_j`` (leading axis
        ``ndof``): they are the R25.4 perturbation warm-start linearization,
        already paid for by the column solves.
        """
        Fz, tangent_of, rhs_of, column_of, *_ = _jac_parts(x, state, data)

        def response(rhs):
            dz, krylov = imp._adjoint_solve(
                Fz, rhs, cfg, rtol=data["jac_tol"],
                max_restarts=certify_maxiter)
            return dz, imp._linear_response_report(
                krylov, rhs, cfg, rtol=data["jac_tol"])

        tangent_chunk = ndof if chunk is None else chunk
        # Right-hand sides and columns by lax.map (see _implicit_evolved_tangent_multi_rhs).
        rhs_batch = jax.lax.map(lambda t: rhs_of(tangent_of(t)), tangent_stack)
        dz_cols, krylov = chunk_map(response, rhs_batch, chunk_size=tangent_chunk)
        cols = jax.lax.map(lambda a: column_of(a[1], tangent_of(a[0])), (tangent_stack, dz_cols))
        return jnp.transpose(cols), dz_cols, _linear_response_summary(krylov)

    # Amortized block-tridiagonal variant.  The *raw* residual formulation
    # (un-preconditioned scalxc-scaled spectral force; implicit.residual_fn)
    # has an exactly block-tridiagonal Jacobian in the radial index
    # (verified numerically: probe response is 0.0 beyond |i-j| = 1); the
    # *preconditioned* formulation is dense in radius because the 1D
    # preconditioner applies per-mode radial tridiagonal *solves*.  Both
    # share the fixed point, so dz_j = -(dF/dz)^{-1} dF/dp t_j is the same
    # through either: assemble the raw blocks with chunked three-surface VJPs
    # (~3*mn reverse linearizations, dof-count independent), factor once (solvax
    # block Thomas), backsolve every dof RHS, then one warm-started GMRES pass
    # per column certifies cfg.adjoint_tol (solvax checks the initial residual
    # first, so columns already at tolerance cost one matvec).
    active_fields = imp._active_state_fields(cfg)
    m_block = len(active_fields) * int(np.asarray(mask_np.R_cos).shape[1])
    if jac_chunk_size == "auto":
        probe_chunk = _auto_jac_chunk(m_block)
    elif jac_chunk_size is None:
        probe_chunk = m_block
    else:
        probe_chunk = chunk

    # A single term may differentiate itself along all the columns at once: ``fun.columns(equilibrium, point,
    # tangents)`` with ``fun(*equilibrium(*point))`` the term, ``tangents`` stacked first and the rows raveled.
    # Not for a term with host roots, which ``fun.columns`` does not get.
    term_columns = (getattr(objective_terms[0][0], "columns", None)
                    if len(objective_terms) == 1 and bands[0] is None and root_owners[0] is None else None)

    def jacobian_rows_block(x: jnp.ndarray, state, data, bands=None, columns=None):
        """``jacobian_rows`` via one block-tridiagonal factorization (R25.2).

        Same Jacobian as the default path to ``cfg.jacobian_adjoint_tol``
        (the GMRES corrector runs against the identical preconditioned system) at a
        cost that does not grow with the boundary-dof count.  Returns the
        certified per-dof responses ``dz_j`` alongside the rows (the R25.4
        perturbation warm-start linearization, same contract as
        ``jacobian_rows``).  ``bands`` are the config's shared block
        factorization at ``state`` (``imp._block_bands``); a traced caller
        omits them and the graph builds its own.  ``columns`` selects the dofs
        (default all) when the host splits the column chunks over threads.
        """
        _, tangent_of, _, column_of, (params, frozen, P, z_star), equilibrium = \
            _jac_parts(x, state, data)
        stack = tangent_stack if columns is None else tuple(t[columns] for t in tangent_stack)
        tangent_batch = jax.vmap(tangent_of)(stack)
        tangent_chunk = ndof if chunk is None else chunk
        dz0, report = imp._implicit_evolved_tangent_multi_rhs(
            params, cfg, frozen, mask_const, tangent_batch,
            active_fields=active_fields, probe_chunk_size=probe_chunk,
            response_chunk_size=tangent_chunk, certify_rtol=data["jac_tol"],
            certify_maxiter=certify_maxiter, bands=bands,
        )

        def column(args):
            tp_stack, dz = args
            tp = tangent_of(tp_stack)
            return column_of(dz, tp), dz

        if term_columns is not None:
            cols = data["weights"][0] * term_columns(
                equilibrium, (z_star, params), (jax.vmap(P)(dz0), tangent_batch))
            return jnp.transpose(cols), dz0, _linear_response_summary(report)
        # lax.map, not a vmapped chunk: jaxlib 0.6 algsimp miscompiles the batched jvp.
        cols, dz_cols = jax.lax.map(column, (stack, dz0))
        return jnp.transpose(cols), dz_cols, _linear_response_summary(report)

    if jac_solver not in ("auto", "block", "gmres", "reverse"):
        raise ValueError(
            "jac_solver must be 'auto', 'block', 'gmres', or 'reverse', "
            f"got {jac_solver!r}")
    if jac_solver in ("auto", "block"):
        jac_impl = jacobian_rows_block
    else:
        jac_impl = jacobian_rows
    jac_jit = _problem_jit(
        problem_jit_key, "jac", lambda: jax.jit(jac_impl))
    gmres_jit = _problem_jit(
        problem_jit_key, "jac_gmres", lambda: jax.jit(jacobian_rows))

    def block_columns(x, state, roots, bands):
        """``jac_jit`` with its column chunks split over the config's probe threads.

        The slices hold whole chunks, so every thread runs one compiled program and the
        columns, state responses and certificate are those of a single call.
        """
        width = ndof if chunk is None else chunk
        chunks = ndof // width
        split = max((k for k in range(1, imp.probe_workers(cfg) + 1) if chunks % k == 0), default=1)
        if jac_impl is not jacobian_rows_block or term_columns is not None or ndof % width or split == 1:
            return jac_jit(x, state, roots, bands)
        slices = np.split(np.arange(ndof), split)
        with concurrent.futures.ThreadPoolExecutor(split) as pool:
            parts = list(pool.map(lambda c: jac_jit(x, state, roots, bands, c), slices))
        certificates = np.stack([np.asarray(part[2]) for part in parts])
        worst = np.argmax(certificates[:, 2] / np.maximum(certificates[:, 3], np.finfo(float).tiny))
        summary = np.array([
            certificates[:, 0].max(), certificates[:, 1].sum(), certificates[worst, 2],
            certificates[worst, 3], certificates[:, 4].sum(), certificates[:, 5].sum()])
        return (jnp.concatenate([part[0] for part in parts], axis=1),
                jax.tree.map(lambda *leaves: jnp.concatenate(leaves), *[part[1] for part in parts]),
                summary)
    reverse_width = ndof if chunk is None else chunk

    def reverse_pullback(x, state, status, cotangent_of, count, data):
        """Rows ``cotangent_of(i)^T J`` for ``i < count`` at one solved state.

        Each row is pulled back to the state and the direct ``x`` path, the
        state cotangent goes through one shared raw block factorization
        (``imp._block_state_pullback``), and ``params_of`` maps the result
        back to ``x``.  Mapping the pullback of ``residual_rows`` instead
        repeats the implicit rule's factorization in every chunk, because XLA
        does not hoist it out of the map (1.77 s per extra chunk against
        1.52 s for one factorization on the seed QA problem).  Rows run in
        batches of the tangent-lane width: ``jax.jacrev`` would vmap every
        row's adjoint at once.  A failed trial keeps the penalty rows' direct
        derivative and a zero implicit pullback, as ``solve_implicit_status``
        does.
        """
        frozen = jax.lax.stop_gradient(state)
        _, direct = jax.vjp(
            lambda point, solved: rows_at_state(point, solved, status, data),
            x, frozen)
        _, boundary = jax.vjp(lambda point: params_of(point, data), x)
        indices = jnp.arange(count)

        def converged(_):
            pullback = imp._block_state_pullback(
                params_of(x, data), cfg, frozen, mask_const,
                active_fields=active_fields, probe_chunk_size=probe_chunk, tol=data["adjoint_tol"])

            def row(i):
                x_bar, state_bar = direct(cotangent_of(i))
                params_bar, _ = pullback(state_bar)
                return x_bar + boundary(params_bar)[0]

            return chunk_map(row, indices, chunk_size=reverse_width)

        def failed(_):
            return chunk_map(lambda i: direct(cotangent_of(i))[0], indices,
                             chunk_size=reverse_width)

        return jax.lax.cond(status == 0, converged, failed, operand=None)

    def jacobian_rows_reverse(x: jnp.ndarray, data) -> jnp.ndarray:
        """Reverse Jacobian from one solve and one block factorization."""
        state, status, _, _ = imp.solve_implicit_status(
            params_of(x, data), cfg, data["adjoint_tol"])
        return reverse_pullback(
            x, state, status,
            lambda i: jax.nn.one_hot(i, residual_size, dtype=jnp.float64),
            residual_size, data)

    reverse_jit = _problem_jit(
        problem_jit_key, "jac_reverse", lambda: jax.jit(jacobian_rows_reverse))

    def reverse_gradient(x: jnp.ndarray, rows: jnp.ndarray, data) -> jnp.ndarray:
        """``J^T rows`` from one pullback: the reverse lane's scalar gradient."""
        state, status, _, _ = imp.solve_implicit_status(
            params_of(x, data), cfg, data["adjoint_tol"])
        return reverse_pullback(x, state, status, lambda _: rows, 1, data)[0]

    reverse_gradient_jit = _problem_jit(
        problem_jit_key, "gradient_reverse", lambda: jax.jit(reverse_gradient))

    # The strict seed preflight above already evaluated and validated every
    # residual row.  Carry that known shape instead of compiling ``rows_jit``
    # eagerly while the public factory is still returning.
    holder: dict[str, Any] = {
        "nres": residual_size,
        "lin": None,
        "last_jac": None,
        "last_jac_key": None,
        "last_grad": (None, None),
        "failed_trials": 0,
        "derivative_fallbacks": 0,
        "jac_certifier_iterations": 0,
        "jac_certifier_unconverged": 0,
        "jac_certifier_worst": 0,
    }
    # R25.4 perturbation warm start (DESC arXiv:2203.15927 ``eq.perturb``
    # before ``eq.solve``): each jac(x_ref) call stashes its linearization —
    # the converged state plus the per-dof responses dz_j its columns just
    # solved — and every subsequent trial fun(x) deposits the first-order
    # predicted state in implicit._PERTURB_SEED for the host solve to
    # consume, instead of restarting from the unmoved last converged state.
    P_seed = imp._dof_projector(cfg, mask_const)
    edge_seed = imp._edge_mask(cfg)

    def predicted_state(x_trial, x_ref, frozen, dz_cols, data):
        """First-order trial-state prediction around the stashed jac point.

        ``x_pred = frozen + P(sum_j (x_trial - x_ref)_j dz_j) +
        edge*(boundary(p_trial) - frozen)`` through the same dof-projector /
        assemble machinery the implicit residual uses, so the edge row lands
        exactly on the trial boundary (the solver's ``hot_restart_state``
        boundary shift becomes a no-op) and frozen directions stay frozen.
        """
        rt_p = imp.runtime_from_params(params_of(x_trial, data), cfg)
        dz = jax.tree.map(
            lambda d: jnp.tensordot(x_trial - x_ref, d, axes=1), dz_cols)
        z = jax.tree.map(jnp.add, P_seed(frozen), dz)
        return imp._assemble(z, rt_p, frozen, P_seed, edge_seed)

    predicted_state = _problem_jit(
        problem_jit_key, "predicted_state",
        lambda fn=predicted_state: jax.jit(fn))

    def host_evaluate(x, evaluate):
        # A retry can encounter new grid shapes. Compiling their GPU kernels
        # inside a running GPU pure_callback can deadlock. The host optimizer
        # owns this solve; stage only the objective evaluation on its result.
        placed = _place(x)
        params_np = jax.tree.map(np.asarray, params_of(placed, problem_data))
        state, _, status, _, _ = imp._host_solve_and_mask_status(cfg, params_np)
        state = jax.tree.map(_place, state)
        holder["solved"] = (FunctionProblem._key(np.asarray(x, dtype=float)), state)
        return evaluate(placed, state, status, with_roots(x, state, problem_data))

    def forget(key):  # the rows failed here: no derivative held for this point may come back
        if holder["last_jac_key"] == key:
            holder["last_jac_key"] = None
        if holder["last_grad"][0] == key:
            holder["last_grad"] = None, None

    def fun(x: np.ndarray) -> np.ndarray:
        lin = holder["lin"]
        if lin is not None and lin[0].shape == np.shape(x):
            seed = jax.tree.map(
                lambda a: np.asarray(a, dtype=np.float64),
                jax.device_get(predicted_state(*commit_to_single_device(
                    (_place(x), _place(lin[0]), lin[1], lin[2], problem_data)))))
            if all(np.all(np.isfinite(a)) for a in jax.tree.leaves(seed)):
                imp._PERTURB_SEED[cfg] = seed
        try:
            residual = np.asarray(
                jax.device_get(host_evaluate(x, host_rows_jit)), dtype=float)
        except Exception as exc:  # zero-crash policy: penalize a failed solve, don't die
            if holder["nres"] is None or out_of_memory(exc):
                raise
            if roots_failed() and np.array_equal(x, x0):  # a penalty at the start would pass for a result
                raise RuntimeError("the host root search failed at the optimizer's starting point") from exc
            holder["rows"] = FunctionProblem._key(np.asarray(x, dtype=float)), exc.with_traceback(None)
            forget(holder["rows"][0])
            holder["failed_trials"] += 1
            return np.full((holder["nres"],), 1.0e6)
        finally:
            imp._PERTURB_SEED.pop(cfg, None)  # one-shot: never leak a seed
        error = None
        if not np.all(np.isfinite(residual)):  # one row that is not finite fails them all, like an exception
            error = FloatingPointError("the residual rows at this point are not finite")
            if holder["nres"] is None:
                raise error
            residual = np.full(residual.shape, 1.0e6)
        holder["rows"] = FunctionProblem._key(np.asarray(x, dtype=float)), error
        if error is not None:
            forget(holder["rows"][0])
        if error is not None or imp._LAST_STATUS_ERROR.get(cfg) is not None:
            holder["failed_trials"] += 1
        if not holder.get("seed_certified") and np.array_equal(
                np.asarray(x, dtype=float), x0):
            holder["seed_certified"] = certified_trial(x)
            if not holder["seed_certified"]:
                refined = imp._LAST_REFINED.get(cfg)
                anchor = imp._SOLVE_STATS.get(cfg, {}).get("anchor_residual")
                missed = refined is not None and refined[2] and anchor is not None
                raise VmecConvergenceError(
                    "the optimizer's starting point has no certified "
                    "equilibrium"
                    + (f": the solve converged, but its fixed-point anchor "
                       f"ends at |F| = {anchor:.1e}, above refine_tol = "
                       f"{cfg.refine_tol:.1e}" if missed else "")
                    + "; it would be scored as the failed-solve penalty (cost "
                    "~5e11, zero gradient) and the stage would stop there",
                    hint=("pass refine_tol above that residual (numpy.inf "
                          "differentiates the solved state unrefined)" if missed
                          else "re-seed the stage from a converged boundary, or "
                          "raise forward_max_iterations / lower the resolution"))
        holder["nres"] = residual.size
        return residual

    def reverse_data(x):
        """``data`` for a host reverse program: host roots found at the state that program solves."""
        if not any(owner is not None for owner in root_owners):
            return problem_data
        solved = holder.get("solved")
        if solved is not None and solved[0] == FunctionProblem._key(x):
            state = solved[1]
        else:
            params_np = jax.tree.map(np.asarray, params_of(_place(x), problem_data))
            state = jax.tree.map(_place, imp._host_solve_and_mask(cfg, params_np)[0])
        return with_roots(x, state, problem_data)

    def jac_fn(x: np.ndarray, *, rows_computed: bool = False) -> np.ndarray:
        with imp._timed(cfg, "jacobian"):
            return jacobian_host(x, rows_computed)

    def use_reverse():
        if reverse_only:
            if jac_solver != "auto":
                method = "block_tridiagonal" if jac_solver == "block" else "forward_gmres"
                raise TypeError(
                    f"implicit_jacobian_method={method!r} differentiates every row in forward mode, but a row "
                    "defines only a reverse-mode rule (jax.custom_vjp). Use 'auto' or 'reverse_adjoint'.")
            notice_once("jacobian-reverse-only", "a row has only a reverse-mode derivative (jax.custom_vjp), "
                        "so the automatic method computes Jacobians with the reverse adjoint")
            return True
        return jac_solver == "reverse" or (jac_solver == "auto" and holder["nres"] == 1)

    def jacobian_host(x: np.ndarray, rows_computed: bool) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        x_key = FunctionProblem._key(x)
        params_np = jax.tree.map(
            lambda a: np.asarray(a, dtype=np.float64),
            params_of(_place(x), problem_data))
        # Rows are shared only inside one evaluation: a term can fail at a point
        # where it succeeded before. The solve and the host roots at this x are
        # reused, and the refreshed status is the one certified below.
        if not rows_computed:
            fun(x)
        if not certified_trial(x):
            holder["lin"] = None
            return failure_jacobian(x)
        # A certified equilibrium is not enough: the rows must have been computed.
        if holder["rows"][1] is not None:
            holder["lin"] = None
            raise holder["rows"][1]
        # The rows are new but their derivative is that of the identical x. Host
        # roots are excluded: a visit elsewhere makes the next call search anew.
        if not has_roots and holder["last_jac_key"] == x_key:
            return holder["last_jac"].copy()

        def solved_state():
            # The jitted Jacobians take the solved state as an argument: an
            # in-graph pure_callback solve makes JAX refuse to write the
            # executable to the persistent cache, so every process paid the
            # full (~50 s) Jacobian compile.  The trial evaluation at this
            # point already holds the state the callback would return.
            solved = holder.get("solved")
            if solved is not None and solved[0] == x_key:
                return solved[1]
            state, _ = imp._host_solve_and_mask(cfg, params_np)
            return jax.tree.map(_place, state)

        def reverse_candidate() -> np.ndarray:
            candidate = np.asarray(
                jax.device_get(reverse_jit(_place(x), reverse_data(x))), dtype=float
            )
            if not np.all(np.isfinite(candidate)):
                raise AdjointSolveError(
                    message="certified reverse Jacobian fallback failed",
                    hint="increase the reverse-adjoint Krylov budget",
                )
            holder["lin"] = None
            return candidate

        primary_error = None
        reverse = use_reverse()
        try:
            if reverse:
                if has_roots:
                    with_roots(x, solved_state(), problem_data)  # raises while the root search fails
                jac = reverse_candidate()
            else:
                state = solved_state()
                bands = (imp._block_bands(
                    cfg, jax.tree.map(_place, params_np), state, mask_const)
                    if jac_impl is jacobian_rows_block else None)
                rows, dz_cols, summary = block_columns(
                    _place(x), state, with_roots(x, state, problem_data), bands)
                jac = np.asarray(jax.device_get(rows), dtype=float)
                _record_linear_response(holder, summary, cfg)
                jac, used_reverse = _select_host_jacobian(
                    jac, summary, jac_solver=jac_solver,
                    reverse_candidate=reverse_candidate,
                )
                if used_reverse:
                    holder["derivative_fallbacks"] += 1
                elif warm_start == "perturbation":
                    holder["lin"] = (x.copy(), state, dz_cols)
        except Exception as exc:
            if isinstance(exc, AdjointSolveError) and jac_solver != "auto":
                raise
            primary_error = exc
            jac = None

        # The amortized block factorization is fastest, but a difficult new
        # accepted point can occasionally make its warm corrector non-finite.
        # Retry through the independent certified per-column GMRES lane before
        # rejecting the derivative.  This fallback is paid only on failure.
        if jac is None or not np.all(np.isfinite(jac)):
            if not reverse_only and jac_solver in ("auto", "block"):
                try:
                    state = solved_state()
                    rows, dz_cols, summary = gmres_jit(
                        _place(x), state, with_roots(x, state, problem_data))
                    candidate = np.asarray(jax.device_get(rows), dtype=float)
                    _record_linear_response(holder, summary, cfg)
                    candidate, used_reverse = _select_host_jacobian(
                        candidate, summary, jac_solver=jac_solver,
                        reverse_candidate=reverse_candidate,
                    )
                    if np.all(np.isfinite(candidate)):
                        holder["derivative_fallbacks"] += 1
                        if warm_start == "perturbation" and not used_reverse:
                            holder["lin"] = (x.copy(), state, dz_cols)
                        holder["last_jac"] = candidate.copy()
                        holder["last_jac_key"] = x_key
                        return candidate
                except Exception as exc:
                    primary_error = exc
            # No Jacobian from memory here: a held one for this x was returned above,
            # and with host roots it may belong to other roots.
            holder["failed_trials"] += 1
            if primary_error is not None:
                raise primary_error
            raise FloatingPointError("non-finite initial residual Jacobian")
        if np.all(np.isfinite(jac)):
            holder["last_jac"] = jac.copy()  # callers may scale theirs in place
            holder["last_jac_key"] = x_key
        return jac

    def residual_and_jac(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Rows and Jacobian of one evaluation; failed rows give neither."""
        rows = fun(x)
        if holder["rows"][1] is not None:
            raise holder["rows"][1]
        return rows, jac_fn(x, rows_computed=True)

    def refuse_failed_start(x: np.ndarray) -> None:
        if np.array_equal(x, x0):
            raise RuntimeError("the residual rows failed at the optimizer's starting point") from holder["rows"][1]

    def value_and_grad(x: np.ndarray):
        """Host scalar pair used by SciPy and the public problem object.

        Objective-term problems assemble the pair from the same certified
        residual/Jacobian lane the least-squares driver uses (``0.5 r.r``,
        ``J^T r``): one warm memoized host solve, the block-factorized
        implicit Jacobian, and the perturbation warm-start stash.  The reverse
        lane pulls back ``r`` once instead of assembling ``J``.  Scalar-loss problems keep the
        single reverse adjoint.  Both lanes gate on
        :func:`certified_trial`: a trial without a usable fixed point gets
        the smooth consistent penalty pair instead of a derivative of an
        uncertifiable state, so BFGS-family line searches always see
        value/slope pairs they can digest.
        """
        xh = np.asarray(x, dtype=float)
        if xh.shape != x0.shape:  # malformed input: no solve, finite wall
            return failure_value_and_gradient(xh)
        if traceable_scalar is None:
            residual = fun(xh)
            if certified_trial(xh):
                if holder["rows"][1] is not None:  # ``fun`` returned penalty rows and counted the trial
                    refuse_failed_start(xh)
                    return failure_value_and_gradient(xh)
                value = 0.5 * float(residual @ residual)
                if jac_solver == "reverse" or (residual_size > 1 and use_reverse()):
                    # The reverse lane needs J^T r, not J: one pullback of r.
                    # A one-row problem's Jacobian already costs one pullback,
                    # so the automatic lane keeps its memoized Jacobian.  A
                    # non-finite result goes through the Jacobian lane below,
                    # which owns the retries and the typed errors.
                    key = FunctionProblem._key(xh)
                    if not has_roots and holder["last_grad"][0] == key:
                        return value, holder["last_grad"][1]
                    gradient = np.asarray(jax.device_get(reverse_gradient_jit(
                        _place(xh), _place(residual), reverse_data(xh))), dtype=float)
                    if np.isfinite(value) and np.all(np.isfinite(gradient)):
                        holder["last_grad"] = key, gradient
                        holder["lin"] = None
                        holder["scalar_certified"] = True
                        return value, gradient
                gradient = jac_fn(xh, rows_computed=True).T @ residual
                if (
                    holder.get("last_jac_key") == FunctionProblem._key(xh)
                    and np.isfinite(value)
                    and np.all(np.isfinite(gradient))
                ):
                    holder["scalar_certified"] = True
                    return value, gradient
            if imp._LAST_STATUS_ERROR.get(cfg) is None:
                holder["failed_trials"] += 1  # raised solves counted by fun
            return failure_value_and_gradient(xh)
        scalar_fun_host(xh)  # establish the memoized trial solve and status
        if not certified_trial(xh):
            holder["failed_trials"] += 1
            return failure_value_and_gradient(xh)
        try:
            value, grad = value_grad_jit(_place(xh), problem_data)
            value = float(jax.device_get(value))
            grad = np.asarray(jax.device_get(grad), dtype=float)
        except Exception as error:
            if not holder.get("scalar_certified") or out_of_memory(error):
                raise
            holder["failed_trials"] += 1
            return failure_value_and_gradient(xh)
        if np.isfinite(value) and np.all(np.isfinite(grad)):
            holder["scalar_certified"] = True
            return value, grad
        if not holder.get("scalar_certified"):
            raise FloatingPointError("non-finite initial objective or gradient")
        holder["failed_trials"] += 1
        return failure_value_and_gradient(xh)

    def scalar_fun_host(x: np.ndarray) -> float:
        """Host scalar value without derivative work, penalty-consistent.

        Returns the exact objective at certified trials and the same smooth
        penalty value :func:`value_and_grad` pairs with its penalty
        gradient otherwise, so separate ``fun``/``jac`` callables (the SciPy
        minimize contract) never disagree about a rejected trial.
        """
        xh = np.asarray(x, dtype=float)
        if xh.shape != x0.shape:  # malformed input: no solve, finite wall
            return failure_value_and_gradient(xh)[0]
        if traceable_scalar is None:
            residual = fun(xh)
            if certified_trial(xh):
                if holder["rows"][1] is not None:
                    refuse_failed_start(xh)
                    return failure_value_and_gradient(xh)[0]
                value = 0.5 * float(residual @ residual)
                if np.isfinite(value):
                    return value
            return failure_value_and_gradient(xh)[0]
        try:
            value = float(jax.device_get(host_evaluate(xh, host_scalar_jit)))
        except Exception as error:
            if not holder.get("scalar_certified") or out_of_memory(error):
                raise
            return failure_value_and_gradient(xh)[0]
        if not (np.isfinite(value) and certified_trial(xh)):
            return failure_value_and_gradient(xh)[0]
        return value

    input_from_x, x_from_input = dofs.unpack, dofs.pack

    def equilibrium_from_x(
        x: np.ndarray, *, newton_iterations: int = 10
    ) -> Equilibrium:
        """Materialize the certified state used by the objective at ``x``."""
        from .extender import (
            VmecExtender, VmecInteriorField, _source_nphi_for_digits)

        x = np.asarray(x, dtype=float)
        params_np = jax.tree.map(
            lambda a: np.asarray(a, dtype=np.float64),
            params_of(_place(x), problem_data))
        hit = imp._LAST_SOLVE.get(cfg)
        if (
            hit is None
            or hit[0] != imp._params_key(params_np)
            or imp._LAST_STATUS_ERROR.get(cfg) is not None
        ):
            # Problem construction and accepted optimizer evaluations already
            # leave this exact equilibrium in the host cache.  Avoid compiling
            # a second scalar graph merely to materialize that cached state.
            if traceable_scalar is None:
                fun(x)
            else:
                scalar_fun_host(x)
            hit = imp._LAST_SOLVE.get(cfg)
        if not certified_trial(x):
            raise RuntimeError(
                "decision vector did not produce a usable VMEC equilibrium"
            )
        # The objective reads the fixed-point-refined state, not the host
        # solve.  The factory preflight caches only the host solve, so refine
        # it here (a memo hit: no new equilibrium solve, no objective graph).
        refined = imp._LAST_REFINED.get(cfg)
        if refined is None or refined[0] != hit[0]:
            imp._host_solve_and_mask_status(cfg, params_np)
            refined = imp._LAST_REFINED.get(cfg)
        if refined is None or refined[0] != hit[0] or refined[2]:
            raise RuntimeError(
                "decision vector did not produce a usable VMEC equilibrium"
            )
        result_input = input_from_x(x)
        result = dataclasses.replace(hit[1], state=refined[1])
        ns = int(np.shape(result.state.R_cos)[0])
        runtime = prepare_runtime(
            result_input,
            resolution_from_input(result_input, ns=ns),
        )
        _, residuals, _ = evaluate_forces(result.state, runtime)
        result = dataclasses.replace(
            result, fsqr=float(residuals.fsqr), fsqz=float(residuals.fsqz),
            fsql=float(residuals.fsql))

        def exterior_field_factory(**kwargs):
            from . import virtual_casing as vc

            nphi = kwargs.pop("nphi", None); ntheta = kwargs.pop("ntheta", None)
            accuracy_check = kwargs.pop("accuracy_check", "warn")
            external_field = kwargs.pop("external_field", None)
            external_parameters = kwargs.pop("external_parameters", None)
            external_field_from_parameters = kwargs.pop(
                "external_field_from_parameters", None)
            external_dof_names = tuple(kwargs.pop("external_dof_names", ()))
            digits = int(kwargs.pop("digits", 6)); levels = kwargs.pop("levels", None)
            # The boundary-sized source grid of the VmecExtender classmethods,
            # not a fixed 32: a high-aspect boundary needs far more.
            chosen = _source_nphi_for_digits(inp, digits)
            nphi = chosen if nphi is None else int(nphi)
            ntheta = chosen if ntheta is None else int(ntheta)
            chunk_size = kwargs.pop("chunk_size", "auto")
            target_chunk_size = kwargs.pop("target_chunk_size", "auto")
            plasma = kwargs.pop("plasma", "auto")
            if plasma not in ("auto", "include", "vacuum"):
                raise ValueError("plasma must be 'auto', 'include', or 'vacuum'")
            if kwargs:
                unexpected = ", ".join(sorted(kwargs))
                raise TypeError(f"unexpected exterior-field options: {unexpected}")
            if plasma == "vacuum":
                return VmecExtender(external_field)

            def surface_data(parameters):
                state, live_runtime = jax_state_runtime(parameters)
                return vc.surface_field_data_from_state(
                    inp, state, runtime=live_runtime, nphi=nphi, ntheta=ntheta)

            return VmecExtender.from_parameterized_surface_data(
                surface_data, _place(x), external_field=external_field,
                external_parameters=external_parameters,
                external_field_from_parameters=external_field_from_parameters,
                external_dof_names=external_dof_names,
                digits=digits, levels=levels, chunk_size=chunk_size,
                target_chunk_size=target_chunk_size, dof_names=tuple(names),
                accuracy_check=accuracy_check)

        return Equilibrium(
            inp=result_input,
            state=result.state,
            runtime=runtime,
            result=result,
            field_factory=lambda: VmecInteriorField.from_parameterized_state(
                inp, jax_state_runtime, _place(x), dof_names=tuple(names),
                newton_iterations=newton_iterations),
            exterior_field_factory=exterior_field_factory,
        )

    def jax_residual_jacobian(x: jnp.ndarray) -> jnp.ndarray:
        reverse = use_reverse()
        if reverse:
            return reverse_jit(x, problem_data)
        rows, _dz_cols, summary = jac_jit(
            x, imp.solve_implicit(params_of(x, problem_data), cfg), problem_data)
        # A transformed JAX function cannot raise the host-side typed error
        # used by an explicitly forced solver. Preserve exactness by falling
        # back to the certified reverse graph inside the compiled program.
        return _select_jax_jacobian(
            rows, summary, lambda: reverse_jit(x, problem_data)
        )

    def residual_value_and_gradient(
            x: jnp.ndarray, data) -> tuple[jnp.ndarray, jnp.ndarray]:
        """JAX scalar pair from the same certified residual/Jacobian lane.

        The gradient is ``J^T r``.  The reverse lane, and the block lane when
        its Jacobian misses the certificate, pull back the one cotangent
        ``r`` instead of assembling the reverse Jacobian row by row.
        """
        params = params_of(x, data)
        state, status, _, _ = imp.solve_implicit_status(params, cfg)
        runtime = imp.runtime_from_params(params, cfg)
        reverse = use_reverse()

        def accepted(_):
            rows = term_rows(state, runtime, data)

            def pulled_back():
                return reverse_pullback(x, state, status, lambda _: rows, 1, data)[0]

            if reverse:
                gradient = pulled_back()
            else:
                jacobian, _dz_cols, summary = jac_jit(
                    x, imp.solve_implicit(params, cfg), data)
                gradient = _select_jax_jacobian(
                    jacobian.T @ rows, summary, pulled_back)
            return 0.5 * jnp.vdot(rows, rows), gradient

        return jax.lax.cond(
            status == 0, accepted,
            lambda _: failure_value_and_gradient_jax(x, data), operand=None,
        )

    residual_value_grad_jit = _problem_jit(
        problem_jit_key, "residual_value_grad",
        lambda: jax.jit(residual_value_and_gradient))

    def residual_value_grad(x: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Concrete calls reuse the host lane's executables; traces inline."""
        if isinstance(x, jax.core.Tracer):
            return residual_value_grad_jit(x, problem_data)
        value, gradient = value_and_grad(np.asarray(jax.device_get(x), dtype=float))
        return _place(np.asarray(value)), _place(gradient)

    def jax_state_runtime(x: jnp.ndarray):
        """Converged implicit state/runtime pair for differentiable field APIs."""
        params = params_of(x, problem_data)
        return imp.solve_implicit(params, cfg), imp.runtime_from_params(params, cfg)

    def host_state_runtime(x):
        """Forward-solved state/runtime pair for plots, without the anchor.

        The derivative anchor (``implicit._refine_fixed_point``) is what makes
        a state fit for an adjoint; a figure only reads fields off it, and on
        the single-stage movie the anchor was 83% of each frame's cost.
        """
        params = imp._device_pin(cfg, jax.tree.map(
            jnp.asarray, params_of(jnp.asarray(x, dtype=float), problem_data)))
        return (imp._host_solve(cfg, params).state,
                imp.runtime_from_params(params, cfg))

    def jax_state_runtime_status(x: jnp.ndarray):
        """Exception-free state/runtime/status triple for composite objectives."""
        params = params_of(x, problem_data)
        state, status, _, _ = imp.solve_implicit_status(params, cfg)
        return state, imp.runtime_from_params(params, cfg), status

    @jax.custom_vjp
    def residual_scalar_public(x: jnp.ndarray) -> jnp.ndarray:
        """Scalar residual cost with the certified ``J.T @ r`` pullback."""
        return scalar_loss_jit(x, problem_data)

    def residual_scalar_public_fwd(x):
        value, gradient = residual_value_grad(x)
        return value, gradient

    def residual_scalar_public_bwd(gradient, cotangent):
        return (cotangent * gradient,)

    residual_scalar_public.defvjp(
        residual_scalar_public_fwd, residual_scalar_public_bwd)

    if return_problem:
        jax_jac_public = jax_residual_jacobian
        names = dofs.names()
        scales = (
            np.ones_like(np.asarray(x0, dtype=float))
            if problem_scales is None else np.asarray(problem_scales, dtype=float)
        )
        residual_fun = None if traceable_scalar is not None else fun
        residual_jac_fun = None if traceable_scalar is not None else jac_fn
        return problem_class(
            np.asarray(x0, dtype=float),
            fun=scalar_fun_host,
            value_and_grad=value_and_grad,
            residual=residual_fun,
            residual_jac=residual_jac_fun,
            residual_and_jac=None if traceable_scalar is not None else residual_and_jac,
            jax_fun=(
                functools.partial(scalar_loss_jit, data=problem_data)
                if traceable_scalar is not None else residual_scalar_public
            ),
            jax_value_and_grad=(
                functools.partial(value_grad_jit, data=problem_data)
                if traceable_scalar is not None else residual_value_grad
            ),
            jax_residual=(None if traceable_scalar is not None
                          else functools.partial(rows_jit, data=problem_data)),
            jax_residual_jac=(None if traceable_scalar is not None else jax_jac_public),
            names=names,
            bounds=problem_bounds,
            scales=scales,
            evaluation_progress=evaluation_progress,
            reuse_pairs=traceable_scalar is not None,  # rows can fail and recover at one x
            input_from_x=input_from_x,
            x_from_input=x_from_input,
            equilibrium_from_x=equilibrium_from_x,
            boundary_from_x=dofs.boundary_arrays,
            metadata={
                "derivative_method": "implicit",
                "derivative_description": (
                    "exact derivatives of the converged equilibrium by "
                    "implicit differentiation"
                ),
                "weight_semantics": weight_semantics,
                "weight_description": (
                    "weight multiplies squared cost"
                    if weight_semantics == "cost"
                    else "weight multiplies residual"
                ),
                "max_mode": max_mode,
                "vary_major_radius": vary_major_radius,
                "term_slices": term_slices,
                "config": cfg,
                "holder": holder,
                "input": inp,
                "jax_state_runtime": jax_state_runtime,
                "jax_state_runtime_status": jax_state_runtime_status,
                "certified_trial": certified_trial,
                "host_state_runtime": host_state_runtime,
                "jax_residual_from_state": functools.partial(
                    term_rows, data=problem_data),
                "jax_failure_value": lambda x: failure_value_and_gradient_jax(
                    x, problem_data)[0],
                "residual_size": residual_size,
            },
        )

    monitor = None
    if minimize_method is None:
        scipy_kwargs.setdefault("verbose", 2 if verbose else 0)
        result = scipy.optimize.least_squares(
            fun, np.asarray(x0, dtype=float), jac=jac_fn, **scipy_kwargs)
    else:
        monitor = _configure_scipy_monitor(
            x0, value_and_grad, cfg, holder, verbose, scipy_kwargs
        )
        # Line searches can probe the scalar value without also solving an
        # implicit adjoint at every rejected trial. SciPy requests the exact
        # gradient only where the selected method needs it.
        def gradient_host(x):
            return value_and_grad(x)[1]

        result = scipy.optimize.minimize(
            scalar_fun_host, np.asarray(x0, dtype=float), jac=gradient_host,
            method=minimize_method, **scipy_kwargs)
        if "jac" not in result:  # scipy may skip evaluation if every dof is fixed
            result.fun, result.jac = value_and_grad(result.x)
        result.cost = float(result.fun)
        result.optimality = float(np.linalg.norm(result.jac, ord=np.inf))
        result.monitor = monitor
    result.input = dofs.unpack(result.x)
    stats = imp._SOLVE_STATS.get(cfg)
    result.solve_stats = None if stats is None else dict(stats)
    result.failed_trials = holder["failed_trials"]
    result.derivative_fallbacks = holder["derivative_fallbacks"]
    try:
        # Hot-seed the diagnostic re-solve from the stage's last converged
        # trial state: the optimizer's final x was just solved
        # by the implicit path, so this converges in ~1 sweep instead of
        # repeating a full cold solve per continuation stage.
        seed = imp._HOT_CACHE.get(cfg)
        try:
            result.equilibrium = solve_equilibrium(
                result.input, initial_state=seed, **solve_kwargs)
        except Exception:
            if seed is None:
                raise
            # ns-mismatched seed (different ladder) must not cost the
            # diagnostic: fall back to the plain cold solve.
            result.equilibrium = solve_equilibrium(result.input, **solve_kwargs)
    except Exception:  # pragma: no cover - diagnostic attribute only
        result.equilibrium = None
    return result


def _configure_scipy_monitor(
    x0: np.ndarray,
    value_and_grad: Callable,
    cfg: Any,
    holder: dict[str, Any],
    verbose: int,
    scipy_kwargs: dict[str, Any],
) -> OptimizationMonitor | None:
    """Install VMEX's monitor unless SciPy already has a callback."""
    if not verbose or "callback" in scipy_kwargs:
        return None
    problem = FunctionProblem(
        np.asarray(x0, dtype=float),
        value_and_grad=value_and_grad,
        metadata={"config": cfg, "holder": holder},
    )
    monitor = OptimizationMonitor(problem)
    scipy_kwargs["callback"] = monitor
    return monitor
