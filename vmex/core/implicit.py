"""Implicit differentiation of the fixed-boundary equilibrium (§6).

The converged equilibrium is a root of ``F(x, p) = 0`` with ``x`` the
:class:`~vmex.core.solver.SpectralState` and ``p`` the differentiable
run parameters (:class:`ImplicitParams`: dense INDATA boundary arrays,
``phiedge``, ``pres_scale``, ``curtor`` and the ``am/ai/ac`` profile
coefficients).  :func:`solve_implicit` wraps the opaque host solver
(:func:`vmex.core.solver.solve` / ``solve_multigrid``) in
``jax.custom_vjp``; the backward pass solves the adjoint linear system

    ``(dF/dx)^T lambda = g_x``

exactly: at the root the gradient needs only the multiplier of the raw force
residual, whose Jacobian is block tridiagonal in radius, so one transposed
block-Thomas solve refined once against an independent pullback, staged as one
reusable per-config executable (``_adjoint_block_core``), returns
``g_p - mu^T dF_raw/dp`` with one more VJP, O(1) memory in the forward
iteration count.  Recycling GCROT(m, k) on the preconditioned transpose
(``_adjoint_gcrot_core``) is the host fallback when that certificate fails.
The adjoint solve executes host-eagerly on the caller's
thread and is bound to the config's carried device on its own (see the
"Adjoint execution site" section note); its convergence is enforced, a
missed certificate raises the typed
:class:`~vmex.core.errors.AdjointSolveError` instead of silently returning a
plausible-but-wrong gradient, and setting ``VMEX_ADJOINT_DEBUG=1`` prints
per-stage device/norm lines for hardware placement triage.

Residual formulation (documented choice)
----------------------------------------
``F`` is the **self-consistently preconditioned force** ``gc`` of a single
fresh :func:`~vmex.core.solver.evaluate_forces` pass (``cache=None``):
the ``bcovar.f`` preconditioner/force norms/``tcon`` are *recomputed from the
current* ``(x, p)`` rather than frozen at the converged cache.  This makes
``F`` a fixed, smooth function of ``(x, p)``, required by the implicit
function theorem, while remaining exactly as well-conditioned as VMEC's own
preconditioned iteration.  Correctness: ``gc = M(x, p) f(x, p)`` with ``f``
the raw (``scalxc``-scaled) spectral force and ``M`` the invertible linear
1D-preconditioner map (``scale_m1`` + ``scalfor`` tridiagonal solves +
``faclam``).  At the root, ``dF = M df + dM f = M df`` up to ``O(|f|) =
O(ftol)``, so the implicit gradients of the preconditioned residual equal
those of the raw force residual to solver accuracy, and GMRES on ``dF/dx``
inherits the preconditioning for free.  The raw-force formulation
(``formulation="raw"``) is kept for the informational with/without-
preconditioner comparison in the tests.

The m=1 constrained Z force is evaluated in its converged branch (zeroed, as
``residue.f90`` does once ``fsqz < 1e-6``), so the constrained combinations
are *not* degrees of freedom.  VMEC2000 releases them before that threshold,
which leaves each root where its own iteration path did, and they move the
surfaces.  Implicit host solves therefore never release them
(:data:`vmex.core.solver.HOLD_M1`): they stay on the ``profil3d.f`` guess
of the input, and the assembled state takes them from ``p`` (:func:`_held`),
so the root and its derivative are functions of the input alone.

Anchoring the fixed point
-------------------------
The theorem applies at a root of ``F``, and the host solver does not stop at
one: ``ftol`` gates the sum of SQUARES of the force, so a solve it reports
converged still returns with ``|F| ~ sqrt(ftol)`` (2.7e-07 at ``ftol = 1e-12``
on ``basic_non_stellsym_simsopt``).  Where ``dF/dz`` carries a small singular
value (the lasym m=1 families, 1.5e-04) that residual is a 1.8e-03
displacement of the state, far enough that a solver-sensitive metric read
there is not the one whose derivative the adjoint computes.  The host
callback therefore Newton-refines the state onto the root
(:attr:`ImplicitConfig.refine_tol`, ``_refined_state``) before any lane reads
it, so the value, the objective's cotangent and the linearization all sit at
the same point.  Both must move together: with only the linearization
refined the two errors stop cancelling (``d(sum DMerc)/d(RBS(1,1))`` against
the frozen-path FD: rel 4.2e-03 at the host state, 5.7e-03 with the
linearization alone refined, 5.4e-07 with both).

Degrees of freedom / boundary handling
--------------------------------------
In fixed-boundary mode the R/Z edge spectral row never evolves: the full
state is assembled as ``x = mask*z + edge_mask*boundary(p) + frozen`` where
``z`` are the evolved dofs, the edge row comes (differentiably) from the
boundary parameters, the m=1 constrained combinations come from the
boundary's interior guess (:func:`_held`), and the remaining entries
(structurally zero families, the lambda axis row overwritten by the
``totzsp`` closure) are frozen constants.  The fixed-boundary dof mask is constructed
directly from those mode-table invariants; :func:`_dof_mask` remains the
independent structural-zero oracle and handles coupled free-boundary maps.

Gradient checking solver-sensitive metrics
------------------------------------------
The adjoint gradient is the derivative of the fixed point of the *frozen*
residual ``F``, the preconditioner/``tcon``/m=1 branch/dof mask are captured
once at the base parameters, not re-derived.
:func:`frozen_path_directional_fd` reproduces the adjoint to solver accuracy.
With the m=1 constrained family held on the input's guess, a cold re-solve
FD is also the map the adjoint differentiates: on ``li383_low_res`` they agree
to 3e-6 on mean iota and 1e-4 on an interior ``Z_sin`` objective, where the
released family left 1-3 % and up to 140x
(``test_li383_resolve_fd_matches_the_implicit_derivative``).

Strict and optimization-safe callback lanes
---------------------------------------------
``jax.pure_callback`` converts any host exception into an opaque
``JaxRuntimeError`` that embeds the whole host traceback and *loses* the
typed exception (``__cause__`` is ``None``), breaking the
:mod:`vmex.core.errors` zero-crash taxonomy.  The strict diagnostic lane uses
the relay:
``_host_solve_and_mask`` catches any :class:`~vmex.core.errors.VmecError`,
stashes it in the single-slot ``_HOST_ERROR`` (host callbacks are serialized
per solve) and re-raises a SHORT sentinel ``RuntimeError``;
``_callback_solve`` pops the slot and re-raises the ORIGINAL typed exception
``from None``.  ``im.run`` / :func:`solve_implicit` therefore fail with a
short typed error.  Under ``jax.jit`` the sentinel surfaces at the jit
boundary instead (where the ``optimize.least_squares`` zero-crash penalty
lanes catch it).

Optimization uses :func:`solve_implicit_status` instead.  A typed equilibrium
failure returns a fixed-shape fallback state and status code, after which the
objective selects a finite differentiable penalty.  Unexpected programming
errors still propagate rather than masquerading as rejected trial points.  An
invalid initial point is rejected by a strict host preflight before an
optimizer starts.

Parameter map
-------------
``runtime_from_params`` rebuilds every p-dependent
:class:`~vmex.core.setup.RunSetup` field traceably: the ``readin.f``
boundary processing (with the theta-flip decision frozen from the reference
input. It is discrete), the ``profil1d.f`` flux/pressure/current profiles,
and the ``funct3d.f`` constraint baselines ``rcon0/zcon0`` (which depend on
the boundary only. The edge row of any admissible state).  Its output is
verified against :func:`~vmex.core.setup.run_setup` in
``tests/test_implicit_grad.py``.
"""

from __future__ import annotations

import collections
import concurrent.futures
import contextlib
import dataclasses
import functools
import os
import sys
import time
import types
import weakref
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import numpy as np

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from solvax import (
    auto_chunk_size,
    available_cpus,
    available_memory,
    block_tridiag_matvec,
    block_cyclic_reduction_factor,
    block_thomas_factor,
    block_thomas_solve,
    chunk_map,
    gcrot as _solvax_gcrot,
    gmres as _solvax_gmres,
)

from .._compat import _linearize_with_gpu_workaround
from .device import (
    _GPU_FULL, _GPU_FULL_SEEN, AUTO, _placement_device, _put_numeric_leaves,
    commit_to_single_device, recommended_device, resolve_implicit_device,
)
from .errors import AdjointSolveError, VmecError
from .fields import magnetic_fields, metric_elements
from .fourier import Resolution
from .geometry import (
    apply_lambda_axis_closure, apply_lambda_cos_axis_closure, half_mesh_jacobian, real_space_geometry,
)
from .input import VmecInput
from .multigrid import solve_multigrid
from .restart import skip_ladder_rungs
from .residuals import (
    hold_m1_family, m1_physical_to_constrained, m1_residue_rotation,
    scalxc_scale_force, zero_m1_z_force,
)
from .setup import (
    RadialGrids, _internal_blocks_from_input, flux_profiles, interior_guess,
    rescale_boundary_volume)
from .solver import (
    HOLD_M1, STOP_HOOK, SolveResult, SolverRuntime, SpectralState, _constraint_baselines,
    _balance_m1, _force_to_state, _initial_state, _physical_coefficients, _radial_coefficients,
    _static_tables, evaluate_forces, prepare_runtime, resolution_from_input,
    solve,
)
from .fields import constraint_scaling
from .forces import mhd_forces, spectral_mhd_forces
from .statephysics import _field_chain as _field_chain_shared
from .transforms import (
    physical_to_internal_scale,
    register_pytree_dataclass as _register,
)

__all__ = [
    "ImplicitParams", "ImplicitConfig", "ImplicitSolution",
    "LinearResponseReport",
    "params_from_input", "input_with_params", "runtime_from_params",
    "make_config", "solve_implicit", "solve_implicit_status",
    "solve_implicit_with_aux",
    "implicit_state_tangent_multi_rhs", "implicit_state_pullback_multi_rhs", "run",
    "implicit_state_tangent_raw_block",
    "implicit_state_pullback_multi_rhs_raw_block_transpose",
    "measured_chunk_size",
    "mhd_energy", "plasma_volume", "aspect_ratio", "iota_profile",
    "iota_axis", "iota_edge", "edge_iota", "residual_fn",
    "frozen_path_directional_fd",
]

Array = Any

_STATE_FIELDS = ("R_cos", "R_sin", "Z_cos", "Z_sin", "L_cos", "L_sin")


class LinearResponseReport(NamedTuple):
    """Per-right-hand-side residual certificate for an implicit response."""

    residual_norm: Array
    tolerance: Array
    iterations: Array
    converged: Array


# ---------------------------------------------------------------------------
# Differentiable parameters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImplicitParams:
    """Differentiable run parameters (a JAX pytree).

    ``rbc/rbs/zbc/zbs`` are the *dense INDATA* boundary arrays, shape
    ``(2*ntor + 1, mpol)`` indexed ``[n + ntor, m]`` (physical, un-processed
    - exactly :class:`~vmex.core.input.VmecInput` layout, so e.g.
    ``RBC(0, 1)`` is ``rbc[ntor, 1]``).  ``am/ai/ac`` are the dense profile
    coefficient arrays; ``ac_aux_f`` contains optimizable current-spline knot
    values while the knot positions remain static in the input;
    ``phiedge/pres_scale/curtor`` are scalars.
    """

    rbc: Array
    rbs: Array
    zbc: Array
    zbs: Array
    phiedge: Array
    pres_scale: Array
    curtor: Array
    am: Array
    ai: Array
    ac: Array
    ac_aux_f: Array


_register(ImplicitParams)


def params_from_input(inp: VmecInput, *, device: Any = None) -> ImplicitParams:
    """Extract the differentiable parameters of an input as a pytree.

    Omitted ``device`` (like explicit ``None``) follows ordinary JAX
    placement.  Pass ``device="auto"`` to request VMEX's measured CPU
    preference for implicit Jacobians, or pass ``"cpu"`` / ``"gpu"`` or a
    :class:`jax.Device` explicitly.  High-level optimization entry points
    retain ``device="auto"`` as their default.
    """
    dev = resolve_implicit_device(device, None)
    if dev is None:
        arr = lambda a: jnp.asarray(np.asarray(a, dtype=np.float64))  # noqa: E731
    else:
        arr = lambda a: jax.device_put(np.asarray(a, dtype=np.float64), dev)  # noqa: E731
    return ImplicitParams(
        rbc=arr(inp.rbc), rbs=arr(inp.rbs), zbc=arr(inp.zbc), zbs=arr(inp.zbs),
        phiedge=arr(inp.phiedge), pres_scale=arr(inp.pres_scale),
        curtor=arr(inp.curtor), am=arr(inp.am), ai=arr(inp.ai), ac=arr(inp.ac),
        ac_aux_f=arr([] if inp.ac_aux_f is None else inp.ac_aux_f),
    )


def input_with_params(inp: VmecInput, params: ImplicitParams) -> VmecInput:
    """Host-side: a new :class:`VmecInput` with the parameter values applied."""
    arr = lambda a: np.asarray(a, dtype=np.float64)  # noqa: E731
    return dataclasses.replace(
        inp, rbc=arr(params.rbc), rbs=arr(params.rbs), zbc=arr(params.zbc),
        zbs=arr(params.zbs), phiedge=float(np.asarray(params.phiedge)),
        pres_scale=float(np.asarray(params.pres_scale)),
        curtor=float(np.asarray(params.curtor)),
        am=arr(params.am), ai=arr(params.ai), ac=arr(params.ac),
        ac_aux_f=(None if inp.ac_aux_f is None and np.size(params.ac_aux_f) == 0
                  else arr(params.ac_aux_f)),
    )


# ---------------------------------------------------------------------------
# Static configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ImplicitConfig:
    """Static (non-differentiable) context of one implicit solve."""

    inp: VmecInput
    resolution: Resolution
    ftol: float
    max_iterations: int
    mode: str = "cli"
    multigrid: bool = False
    lconm1: bool = True
    adjoint_tol: float = 1e-11
    #: Tolerance for certifying the *columns* of an implicit residual
    #: Jacobian, kept separate from ``adjoint_tol`` because the two feed
    #: different consumers.  A scalar gradient goes to a quasi-Newton method
    #: that accumulates curvature from it and wants every digit; a
    #: least-squares Jacobian only has to point a trust-region step, and the
    #: block factorization already backsolves every column before the
    #: certifier runs.  Measured on the asymmetric quasi-axisymmetric stage:
    #: the certifier needs 542 iterations to reach 1e-6 and none to reach
    #: 1e-4, for a relative change in the Jacobian of 3.2e-5.
    jacobian_adjoint_tol: float = 1e-4
    #: Restart budget for the Jacobian column certifier.  It corrects a
    #: direct block-tridiagonal solve, so a handful of cycles either lands it
    #: or says the factorization has stopped being a good preconditioner at
    #: this iterate; spending the full ``adjoint_maxiter`` there buys nothing
    #: and costs half an hour per Jacobian on an asymmetric stage.
    jacobian_adjoint_maxiter: int = 10
    adjoint_restart: int = 30
    adjoint_maxiter: int = 300
    #: reverse-adjoint GCROT(m, k) recycling solve (``_adjoint_solve_gcrot``):
    #: inner FGMRES cycle size ``m`` and ``k`` deflation directions.  At high
    #: mode number plain restarted GMRES stalls short of ``adjoint_tol``
    #: within its budget (the truncated cycle loses the small
    #: eigendirections); GCROT converges to the *same* lambda in fewer
    #: matvecs.
    adjoint_gcrot_m: int = 100
    adjoint_gcrot_k: int = 20
    #: Newton-refine the host state onto the root of the frozen residual
    #: whenever ``|F(P(x*), p)|`` exceeds this (``inf`` disables it).  VMEC's
    #: ``ftol`` gates the SUM OF SQUARES of the force, so a solve the host
    #: reports converged still leaves ``|F| ~ sqrt(ftol)`` — 2.7e-07 on
    #: ``basic_non_stellsym_simsopt`` at ``ftol = 1e-12``, which the near-null
    #: m=1 direction there (singular value 1.5e-04) puts 1.8e-03 from the
    #: root.  The implicit-function-theorem derivative holds only AT the root,
    #: so the lane returns the refined state and differentiates there: ``|F|``
    #: drops to ~1e-14 and ``d(sum DMerc)/d(RBS(1,1))`` from rel 4.2e-03 to
    #: 5e-07 against the frozen-path FD, for 14-26% of a forward solve and
    #: 9-14% of a value-and-gradient across the gradient decks.
    refine_tol: float = 1.0e-10
    #: Largest ``(fsqr + fsqz + fsql) / ftol`` accepted for implicit
    #: differentiation when a trial exhausts its iteration budget.  The
    #: adjoint assumes ``F = 0``, so this is the same strict ``1e2`` bar as
    #: every :mod:`vmex.core.optimize` entry point; the free-boundary config
    #: tightens it to ``1.0``.
    max_fsq_ratio: float = 1.0e2
    #: seed repeated host solves from the last converged state of this config
    #: (optimization trials; the fixed point — hence the gradient — is
    #: unchanged, only the iteration count drops).  Makes the callback
    #: stateful across calls, so keep False for one-shot/diagnostic use.
    hot_restart: bool = False
    #: the RESOLVED placement device (a ``jax.Device``) or ``None``.  Carried
    #: in the static config so every stage of the operation — the
    #: ``pure_callback`` host solve (which may run on a runtime worker thread
    #: where the caller's thread-local ``jax.default_device`` context does
    #: NOT apply), the cached runtime template, the custom-VJP backward and
    #: the multi-RHS pullback — re-enters the same device context on its own,
    #: without relying on an outer user-supplied context.  Without this, a
    #: gradient evaluated outside such a context creates its constants on
    #: JAX's default device and mixes devices with the committed state.
    device: Any = None
    #: The CPU when the caller asked for ``device="cpu"``: the forward solve
    #: then stays there too.  ``None`` leaves it to the solver's per-stage
    #: ``"auto"`` policy.
    forward_device: Any = None

    def _structure(self) -> tuple:
        """Content token without the adjoint tolerances (cached)."""
        token = self.__dict__.get("_token")
        if token is None:
            token = _structural_token(self)
            object.__setattr__(self, "_token", (token, hash(token)))
            return self._structure()
        return token[0]

    # Equality and hash are structural: configs that differ only in the
    # adjoint tolerances share every executable keyed on them.  Those
    # tolerances reach the staged adjoints as traced arguments, never as
    # trace-time constants.
    def __eq__(self, other):
        return self is other or (
            isinstance(other, ImplicitConfig) and self._structure() == other._structure())

    def __hash__(self):
        self._structure()
        return self.__dict__["_token"][1]


def make_config(
    inp: VmecInput,
    *,
    ns: int | None = None,
    ftol: float | None = None,
    max_iterations: int | None = None,
    mode: str = "cli",
    multigrid: bool = False,
    lconm1: bool = True,
    adjoint_tol: float = 1e-11,
    jacobian_adjoint_tol: float = 1e-4,
    jacobian_adjoint_maxiter: int = 10,
    adjoint_restart: int = 30,
    adjoint_maxiter: int = 300,
    adjoint_gcrot_m: int = 100,
    adjoint_gcrot_k: int = 20,
    refine_tol: float = 1.0e-10,
    max_fsq_ratio: float = 1.0e2,
    hot_restart: bool = False,
    device: Any = None,
) -> ImplicitConfig:
    """Build the static config; ``resolution`` is the (final-stage) grid.

    ``max_fsq_ratio`` is the largest ``(fsqr + fsqz + fsql) / ftol`` at which
    an iteration-limited solve still counts as derivative-certified (status 0
    of :func:`solve_implicit_status`); a converged solve always does.  The
    default ``1e2`` matches :func:`vmex.core.optimize.make_problem`.

    ``device`` is the already-RESOLVED placement device (pass the result of
    :func:`vmex.core.device.resolve_implicit_device`, not a policy string).
    See :class:`ImplicitConfig.device`.
    """
    if multigrid and ns is None:
        ns = int(np.max(np.asarray(inp.ns_array)))
    resolution = resolution_from_input(inp, ns=ns)
    if ftol is None:
        ftol = float(np.asarray(inp.ftol_array).ravel()[-1])
    if max_iterations is None:
        max_iterations = int(np.asarray(inp.niter_array).ravel()[-1])
    if not np.isfinite(max_fsq_ratio) or max_fsq_ratio <= 0.0:
        raise ValueError("max_fsq_ratio must be finite and positive")
    refine_tol = float(refine_tol)
    if not refine_tol > 0.0:
        raise ValueError("refine_tol must be positive or numpy.inf")
    return _canonical_config(ImplicitConfig(
        inp=inp, resolution=resolution, ftol=float(ftol),
        max_iterations=int(max_iterations), mode=str(mode),
        multigrid=bool(multigrid), lconm1=bool(lconm1),
        adjoint_tol=float(adjoint_tol),
        jacobian_adjoint_tol=float(jacobian_adjoint_tol),
        jacobian_adjoint_maxiter=int(jacobian_adjoint_maxiter),
        adjoint_restart=int(adjoint_restart),
        adjoint_maxiter=int(adjoint_maxiter),
        adjoint_gcrot_m=int(adjoint_gcrot_m), adjoint_gcrot_k=int(adjoint_gcrot_k),
        refine_tol=refine_tol,
        max_fsq_ratio=float(max_fsq_ratio),
        hot_restart=bool(hot_restart), device=device,
    ))


def _content_token(value: Any) -> Any:
    """Deterministic hashable token of a config field's *content*."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, np.ndarray):
        return ("ndarray", value.shape, str(value.dtype), value.tobytes())
    if isinstance(value, jax.Array):
        host = np.asarray(value)
        return ("ndarray", host.shape, str(host.dtype), host.tobytes())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (type(value).__qualname__, tuple(
            (f.name, _content_token(getattr(value, f.name)))
            for f in dataclasses.fields(value)))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_content_token(v) for v in value))
    # jax.Device and anything else identity-like: repr is stable in-process.
    return ("repr", repr(value))


#: Bounded: a canonical config is a strong reference, and the weak-keyed
#: ``_LAST_SOLVE`` memo keeps one SolveResult alive per live config -- an
#: unbounded registry would pin a solve per boundary variant in long
#: parameter scans. Eviction only costs a later recompile, never
#: correctness: an evicted instance keeps working, and equal content simply
#: gets a fresh canonical identity afterwards.
_CONFIG_CANON: "collections.OrderedDict[Any, ImplicitConfig]" =     collections.OrderedDict()
_CONFIG_CANON_MAX = 16


#: ``VmecInput`` fields every implicit lane reads through the traced
#: :class:`ImplicitParams`, never from ``cfg.inp`` (the host solve overwrites
#: them with :func:`input_with_params`).
_PARAM_FIELDS = tuple(f.name for f in dataclasses.fields(ImplicitParams))


_TOLERANCES = ("adjoint_tol", "jacobian_adjoint_tol")


def _structural_token(cfg: ImplicitConfig) -> Any:
    """Content token of ``cfg`` with the parameter values of its input left out.

    Only their shapes and the two discrete decisions frozen from the input
    boundary (the ``readin.f`` theta flip and the lasym rotation's zero
    denominator) remain, so configs that differ only in boundary or profile
    values share one canonical instance and every executable keyed on it.
    """
    inp = cfg.inp
    fields = tuple(
        (f.name, ("shape", np.shape(getattr(inp, f.name)))
         if f.name in _PARAM_FIELDS else _content_token(getattr(inp, f.name)))
        for f in dataclasses.fields(inp) if f.compare)
    rbc, zbs = np.asarray(inp.rbc, dtype=float), np.asarray(inp.zbs, dtype=float)
    rotation = (bool(inp.lasym) and int(inp.mpol) >= 2
                and abs(rbc[int(inp.ntor), 1]) + abs(zbs[int(inp.ntor), 1]) == 0.0)
    return (fields, _internal_blocks_from_input(inp)[1], rotation, tuple(
        (f.name, _content_token(getattr(cfg, f.name)))
        for f in dataclasses.fields(cfg) if f.name not in ("inp", *_TOLERANCES)))


def _requested_cpu(device: Any):
    """The CPU device when ``device`` names the CPU explicitly, else ``None``."""
    if isinstance(device, str):
        return jax.local_devices(backend="cpu")[0] if device.strip().lower() == "cpu" else None
    return device if getattr(device, "platform", None) == "cpu" else None


def _canonical_config(cfg: ImplicitConfig) -> ImplicitConfig:
    """One shared instance per config *structure* (``ImplicitConfig`` is
    ``eq=False``, so every identity-keyed cache, the residual lane's static
    argument, ``_LAST_SOLVE``, the template-runtime cache, would otherwise
    miss across the fresh configs :func:`make_config`/:func:`run` mint on
    every objective evaluation: the F4 baseline recompiled the residual lane
    fourteen times per warm repeat on identical content).  The key is
    :func:`_structural_token`: boundary and profile values reach every lane
    as traced :class:`ImplicitParams`, so a config for a moved boundary (the
    next optimizer stage) behaves identically to the canonical one and
    reuses its executables.  Callers treat ``VmecInput`` arrays as frozen
    (the ``dataclasses.replace`` idiom throughout).
    """
    key = (cfg._structure(), cfg.adjoint_tol, cfg.jacobian_adjoint_tol)
    hit = _CONFIG_CANON.get(key)
    if hit is not None:
        _CONFIG_CANON.move_to_end(key)
        return hit
    _CONFIG_CANON[key] = cfg
    while len(_CONFIG_CANON) > _CONFIG_CANON_MAX:
        _CONFIG_CANON.popitem(last=False)
    return cfg


def _device_context(cfg: ImplicitConfig):
    """The config's placement context (a no-op when no device is carried).

    ``getattr`` keeps private linear-solver helpers compatible with minimal
    duck-typed configs that carry only numerical solver controls.
    """
    device = getattr(cfg, "device", None)
    if device is None:
        return contextlib.nullcontext()
    return jax.default_device(device)


def _device_pin(cfg: ImplicitConfig, tree):
    """Explicitly place every array leaf of ``tree`` on ``cfg.device``.

    A ``jax.default_device`` context only steers CONCRETE values created
    while it is entered. It does not bind into a traced computation, so
    under ``jax.value_and_grad`` the staged forward/backward ops still
    follow JAX's default device (verified on hardware: correct forward on a
    non-default GPU, traced gradient collapsing to zero).  ``jax.device_put``
    with an explicit device IS a traceable placement op that survives
    staging, so pinning the pytrees at each transformation boundary
    (custom-VJP forward/backward entries, multi-RHS pullback, cached
    template) forces the staged computation onto the carried device
    regardless of any caller context.  A no-op when no device is carried, and
    for concrete arrays already home: under a trace ``device_put`` would turn
    p-independent constants (the radial grids) into tracers, which consumers
    that read them on the host (DKX's bootstrap rows) cannot take.
    """
    if cfg.device is None:
        return tree
    home = lambda a: isinstance(a, jax.Array) and not isinstance(a, jax.core.Tracer) \
        and a.devices() == {cfg.device}  # noqa: E731
    return jax.tree.map(
        lambda a: jax.device_put(a, cfg.device)
        if isinstance(a, (jax.Array, np.ndarray)) and not home(a) else a,
        tree,
    )


def _params_committed_device(params: ImplicitParams):
    """The single device every concrete committed leaf lives on, else None.

    Used by :func:`run` to make ``device="auto"`` PRESERVE the placement of a
    supplied parameter pytree, as documented.  Tracers (under ``jax.grad``)
    carry no placement, and an uncommitted or mixed pytree has no unambiguous
    home, both return ``None``, falling back to the auto policy; pass
    ``device=`` explicitly in those cases.
    """
    devices = set()
    for leaf in jax.tree.leaves(params):
        if not isinstance(leaf, jax.Array):
            return None
        try:
            leaf_devices = leaf.devices()
        except Exception:  # tracers under jit/grad have no placement
            return None
        if len(leaf_devices) != 1:
            return None
        devices.add(next(iter(leaf_devices)))
        if len(devices) > 1:
            return None
    return devices.pop() if devices else None


def _concrete_build():
    """Context for building a cached host table: concrete even under a trace.

    The first call of a memoized builder can arrive inside an outer
    ``jax.jit`` (``jit(value_and_grad(f))``), where its array ops would be
    staged: tracers would be cached and a nested ``jit`` carrying
    ``compiler_options`` is rejected.  ``ensure_compile_time_eval`` evaluates
    them eagerly instead.  It is entered only inside a trace, because it is
    part of the jit cache key (``eager_constant_folding``) and would make the
    eager path compile a second copy of every lane the builder dispatches.
    """
    from jax._src.core import trace_state_clean
    if trace_state_clean():
        return contextlib.nullcontext()
    return jax.ensure_compile_time_eval()


@functools.lru_cache(maxsize=8)
def _template_runtime(cfg: ImplicitConfig) -> SolverRuntime:
    """Reference (host-built) runtime at the config's base input.

    Cached per config (identity hash, :class:`ImplicitConfig` is ``eq=False``):
    the template is p-independent, and caching both avoids rebuilding it on
    every trial solve of an optimization and keeps
    :func:`runtime_from_params` traceable (the host-side ``run_setup`` logic
    never runs under a trace once the template is a closure constant).

    Built inside the config's device context: the first concrete call may
    come from the ``pure_callback`` host thread (see
    ``_host_solve_and_mask``), where the caller's thread-local
    ``jax.default_device`` does not apply, without the explicit context the
    cached template's p-independent arrays (radial grids, ``scalxc``, axis
    rows) would commit to JAX's default device and poison every runtime
    later assembled from this template on another device.
    """
    with _concrete_build(), _device_context(cfg):
        return _device_pin(cfg, prepare_runtime(
            cfg.inp, cfg.resolution, ftol=cfg.ftol,
            max_iterations=cfg.max_iterations, lconm1=cfg.lconm1,
            use_fft=False,
        ))


# ---------------------------------------------------------------------------
# Traceable parameter -> runtime map (readin.f + profil1d.f, differentiable)
# ---------------------------------------------------------------------------


# structural-signature -> static boundary-packing tables (see
# _boundary_pack_tables).  Keyed by the resolution + the discrete free-boundary
# mode filters (nothing parameter-dependent), so it hits across the fresh
# configs make_config/run mint per call.
_PACK_TABLE_CACHE: dict[tuple, Any] = {}


def _lasym_delta_rotation_traceable(rbc, rbs, zbc, zbs, cfg: ImplicitConfig,
                                    *, mpol: int, ntor: int):
    """Traceable ``readin.f`` lasym theta-normalization.

    Reproduces :func:`vmex.core.setup._lasym_delta_rotation`: rotate theta so
    ``RBS(0, 1) = ZBC(0, 1)``, mixing every ``(n, m)`` pair by ``m*delta``.

    ``delta`` and the ``cos(m*delta)/sin(m*delta)`` mixing are smooth in the
    ``(0, 1)`` coefficients, so both are traced; only the structural ``mpol <
    2`` case and an all-zero m = 1 seed (where ``atan2`` has no derivative)
    come from ``cfg.inp``.  At ``delta == 0`` the rotation is the identity in
    value while its derivative is not, so the body runs there too.
    """
    if mpol < 2:
        return rbc, rbs, zbc, zbs
    r0, z0, s0, c0 = (float(np.asarray(getattr(cfg.inp, f), dtype=float)[ntor, 1])
                      for f in ("rbc", "zbs", "rbs", "zbc"))
    if r0 + z0 == 0.0 and s0 - c0 == 0.0:
        return rbc, rbs, zbc, zbs
    delta = jnp.arctan2(rbs[ntor, 1] - zbc[ntor, 1], rbc[ntor, 1] + zbs[ntor, 1])
    m = jnp.arange(mpol, dtype=rbc.dtype)[None, :]
    cos_md, sin_md = jnp.cos(m * delta), jnp.sin(m * delta)
    rbc_new = rbc * cos_md + rbs * sin_md
    rbs_new = rbs * cos_md - rbc * sin_md
    zbc_new = zbc * cos_md + zbs * sin_md
    zbs_new = zbs * cos_md - zbc * sin_md
    return rbc_new, rbs_new, zbc_new, zbs_new


def _boundary_pack_tables(cfg: ImplicitConfig):
    """Static index/coefficient tables for the vectorized boundary packing.

    Everything :func:`_boundary_from_params` needs that is a *structural*
    function of the resolution and the (discrete) free-boundary mode filters,
    including the ``readin.f`` ``|n|``-accumulation matrices, the ``m > 0`` gate and the
    signed-helical repacking coefficients, precomputed once (host-side numpy)
    so the traceable map is O(1) in graph structure instead of an unrolled
    ``mpol * (2 ntor + 1)`` double loop (whose parameter-VJP XLA compile blows
    up super-linearly at high mode number).  Same arithmetic, bit-identical
    output.  Memoized by structural signature.
    """
    key = (cfg.resolution, bool(cfg.inp.lfreeb),
           int(cfg.inp.mfilter_fbdy), int(cfg.inp.nfilter_fbdy))
    cached = _PACK_TABLE_CACHE.get(key)
    if cached is not None:
        return cached

    res = cfg.resolution
    mpol, ntor = int(res.mpol), int(res.ntor)
    modes = _static_tables(res)[0]
    m_arr = np.asarray(modes.m, dtype=int)
    n_arr = np.asarray(modes.n, dtype=int)
    mn = m_arr.size
    inp = cfg.inp

    # readin.f n-accumulation: |n| aggregation matrices (unsigned / signed).
    n_of_j = np.arange(2 * ntor + 1) - ntor          # n value at row j = n + ntor
    ni_of_j = np.abs(n_of_j)
    isgn_of_j = np.sign(n_of_j).astype(np.float64)   # 0 at n = 0
    agg = np.zeros((ntor + 1, 2 * ntor + 1))
    agg_sgn = np.zeros((ntor + 1, 2 * ntor + 1))
    agg[ni_of_j, np.arange(2 * ntor + 1)] = 1.0
    agg_sgn[ni_of_j, np.arange(2 * ntor + 1)] = isgn_of_j

    # free-boundary mode filters (discrete, frozen from cfg.inp): masking the
    # input to 0 is equivalent to the original per-(m, n) ``continue``.
    keep = np.ones((2 * ntor + 1, mpol))
    if inp.lfreeb:
        for m in range(mpol):
            if 1 < inp.mfilter_fbdy < m:
                keep[:, m] = 0.0
        for j in range(2 * ntor + 1):
            if 0 < inp.nfilter_fbdy < abs(int(n_of_j[j])):
                keep[j, :] = 0.0
    m_pos = (np.arange(mpol) > 0).astype(np.float64)  # m > 0 accumulation gate

    # signed-helical repacking: R_cos = a*rbcc + b*rbss (etc.), coefficients a
    # static per mode (functions of the discrete sign(n)/n==0/m==0 branch).
    ni_k = np.abs(n_arr)
    a = np.zeros(mn); b = np.zeros(mn)   # R_cos = a*rbcc + b*rbss
    c = np.zeros(mn); d = np.zeros(mn)   # Z_sin = c*zbsc + d*zbcs
    e = np.zeros(mn); f = np.zeros(mn)   # R_sin = e*rbsc + f*rbcs (lasym)
    g = np.zeros(mn); h = np.zeros(mn)   # Z_cos = g*zbcc + h*zbss (lasym)
    for k in range(mn):
        mm, nn = int(m_arr[k]), int(n_arr[k])
        if mm == 0 and nn != 0:
            isg = 1.0 if nn > 0 else -1.0
            a[k], b[k], c[k], d[k] = 1.0, 0.0, 0.0, -isg
            e[k], f[k], g[k], h[k] = 0.0, -isg, 1.0, 0.0
        elif nn == 0:
            a[k], b[k], c[k], d[k] = 1.0, 0.0, 1.0, 0.0
            e[k], f[k], g[k], h[k] = 1.0, 0.0, 1.0, 0.0
        elif nn > 0:
            a[k], b[k], c[k], d[k] = 0.5, 0.5, 0.5, -0.5
            e[k], f[k], g[k], h[k] = 0.5, -0.5, 0.5, 0.5
        else:  # nn < 0
            a[k], b[k], c[k], d[k] = 0.5, -0.5, 0.5, 0.5
            e[k], f[k], g[k], h[k] = 0.5, 0.5, 0.5, -0.5

    with _concrete_build():
        tab = types.SimpleNamespace(
            agg=jnp.asarray(agg), agg_sgn=jnp.asarray(agg_sgn),
            keep=jnp.asarray(keep), m_pos=jnp.asarray(m_pos),
            ni_k=ni_k, m_k=m_arr,
            a=jnp.asarray(a), b=jnp.asarray(b), c=jnp.asarray(c), d=jnp.asarray(d),
            e=jnp.asarray(e), f=jnp.asarray(f), g=jnp.asarray(g), h=jnp.asarray(h),
        )
    _PACK_TABLE_CACHE[key] = tab
    return tab


def _boundary_from_params(params: ImplicitParams, cfg: ImplicitConfig):
    """Traceable ``readin.f`` boundary processing (symmetric and lasym inputs).

    Reproduces :func:`vmex.core.setup.boundary_from_input` with the discrete
    decisions, the theta-flip (``lflip``) and the lasym ``delta`` rotate/skip
    branch. Frozen from the reference input (they are discrete functions of
    ``p``, constant in any neighborhood where the gradient exists).  Returns
    the internal-normalized, m=1-constrained signed helical arrays
    ``(R_cos, R_sin, Z_cos, Z_sin)`` plus the physical ``r00``; for
    ``lasym = False`` the ``R_sin``/``Z_cos`` arrays are zero.

    The ``|n|`` accumulation and the signed-helical repacking are vectorized
    over the precomputed :func:`_boundary_pack_tables` (see there).
    """
    res = cfg.resolution
    mpol, ntor = int(res.mpol), int(res.ntor)
    modes, trig = _static_tables(res)[0], _static_tables(res)[1]
    template = _template_runtime(cfg)
    lflip = bool(template.setup.lflip)
    lthreed = ntor > 0
    lasym = bool(res.lasym)

    rbc, rbs, zbc, zbs = (jnp.asarray(a) for a in
                          (params.rbc, params.rbs, params.zbc, params.zbs))
    rbc, rbs, zbc, zbs = rescale_boundary_volume(rbc, rbs, zbc, zbs, cfg.inp)
    if lasym:
        rbc, rbs, zbc, zbs = _lasym_delta_rotation_traceable(
            rbc, rbs, zbc, zbs, cfg, mpol=mpol, ntor=ntor)

    tab = _boundary_pack_tables(cfg)

    # readin.f accumulation into the internal (|n|, m) blocks (vectorized):
    # block[ni, m] = sum_{|n|=ni} [gate] * (+/-1)^{signed} * arr[n, m] * keep.
    def _agg(arr, *, signed=False, m_gate=False):
        out = (tab.agg_sgn if signed else tab.agg) @ (arr * tab.keep)
        return out * tab.m_pos if m_gate else out

    rbcc = _agg(rbc)
    zbsc = _agg(zbs, m_gate=True)
    if lthreed:
        rbss = _agg(rbc, signed=True, m_gate=True)
        zbcs = -_agg(zbs, signed=True)
    else:
        rbss = jnp.zeros_like(rbcc)
        zbcs = jnp.zeros_like(rbcc)
    if lasym:
        rbsc = _agg(rbs, m_gate=True)
        zbcc = _agg(zbc)
        if lthreed:
            rbcs = -_agg(rbs, signed=True)
            zbss = _agg(zbc, signed=True, m_gate=True)
        else:
            rbcs = jnp.zeros_like(rbcc)
            zbss = jnp.zeros_like(rbcc)

    r00 = rbcc[0, 0]

    if lflip:  # flip_theta (init_geometry.f90), decision frozen from cfg.inp
        signs = jnp.asarray((-1.0) ** np.arange(mpol, dtype=float))[None, :]
        keep0 = lambda new, old: new.at[:, 0].set(old[:, 0])  # noqa: E731
        rbcc = keep0(signs * rbcc, rbcc)
        zbsc = keep0(-signs * zbsc, zbsc)
        rbss = keep0(-signs * rbss, rbss)
        zbcs = keep0(signs * zbcs, zbcs)
        if lasym:
            rbsc = keep0(-signs * rbsc, rbsc)
            zbcc = keep0(signs * zbcc, zbcc)
            rbcs = keep0(signs * rbcs, rbcs)
            zbss = keep0(-signs * zbss, zbss)

    # internal blocks -> signed helical packing (setup._helical_from_internal_blocks),
    # vectorized: gather each block at (|n|, m) and combine by the static coeffs.
    gat = lambda block: block[tab.ni_k, tab.m_k]  # noqa: E731
    scale = jnp.asarray(physical_to_internal_scale(modes, trig))
    R_cos = (tab.a * gat(rbcc) + tab.b * gat(rbss)) * scale
    Z_sin = (tab.c * gat(zbsc) + tab.d * gat(zbcs)) * scale
    if lasym:
        R_sin = (tab.e * gat(rbsc) + tab.f * gat(rbcs)) * scale
        Z_cos = (tab.g * gat(zbcc) + tab.h * gat(zbss)) * scale
        R_cos2, Z_sin2, R_sin2, Z_cos2 = m1_physical_to_constrained(
            R_cos[None, :], Z_sin[None, :], R_sin[None, :], Z_cos[None, :],
            modes=modes, lthreed=lthreed, lasym=True, lconm1=cfg.lconm1,
        )
        return R_cos2[0], R_sin2[0], Z_cos2[0], Z_sin2[0], r00

    zeros = jnp.zeros_like(R_cos)
    R_cos2, Z_sin2, _, _ = m1_physical_to_constrained(
        R_cos[None, :], Z_sin[None, :], None, None,
        modes=modes, lthreed=lthreed, lasym=False, lconm1=cfg.lconm1,
    )
    return R_cos2[0], zeros, zeros, Z_sin2[0], r00


def runtime_from_params(params: ImplicitParams, cfg: ImplicitConfig) -> SolverRuntime:
    """Differentiable (traceable) map ``p -> SolverRuntime``.

    Rebuilds every p-dependent :class:`RunSetup` field with jnp operations:
    the processed boundary, the ``profil1d.f`` flux/mass/current profiles
    (through :func:`vmex.core.setup.flux_profiles`, which is traced in
    ``phiedge/pres_scale/curtor/am/ai/ac`` and in ``r00``), the ``profil3d.f``
    interior guess (whose *edge row* is the boundary, the initial interior
    is an initializer only) and the constraint baselines ``rcon0/zcon0``
    (functions of the edge row alone).  All p-independent fields (grids,
    ``scalxc``, axis arrays, static metadata) come from the reference
    runtime.

    Runs inside the config's device context so freshly created constants
    (and the cached template) land on ``cfg.device`` even when the caller
    holds no outer ``jax.default_device`` context.
    """
    with _device_context(cfg):
        return _device_pin(cfg, _runtime_from_params_impl(params, cfg))


def _runtime_from_params_impl(params: ImplicitParams, cfg: ImplicitConfig) -> SolverRuntime:
    template = _template_runtime(cfg)
    setup0 = template.setup
    inp = cfg.inp

    bR_cos, bR_sin, bZ_cos, bZ_sin, r00 = _boundary_from_params(params, cfg)

    grids = RadialGrids(
        s_full=setup0.s_full, s_half=setup0.s_half, sqrts=setup0.sqrts,
        shalf=setup0.shalf, sm=setup0.sm, sp=setup0.sp, hs=setup0.hs,
    )
    shim = types.SimpleNamespace(
        aphi=inp.aphi, bloat=inp.bloat, gamma=inp.gamma,
        spres_ped=inp.spres_ped,
        phiedge=params.phiedge, pres_scale=params.pres_scale,
        curtor=params.curtor,
        pmass_type=inp.pmass_type, am=params.am,
        am_aux_s=inp.am_aux_s, am_aux_f=inp.am_aux_f,
        piota_type=inp.piota_type, ai=params.ai,
        ai_aux_s=inp.ai_aux_s, ai_aux_f=inp.ai_aux_f,
        pcurr_type=inp.pcurr_type, ac=params.ac,
        ac_aux_s=inp.ac_aux_s, ac_aux_f=params.ac_aux_f,
    )
    prof = flux_profiles(shim, grids, r00=r00, signgs=setup0.signgs,
                         lflip=setup0.lflip)

    modes, trig = _static_tables(cfg.resolution)[0], _static_tables(cfg.resolution)[1]
    state = interior_guess(
        boundary_R_cos=bR_cos, boundary_R_sin=bR_sin,
        boundary_Z_cos=bZ_cos, boundary_Z_sin=bZ_sin,
        raxis_c=setup0.raxis_c, raxis_s=setup0.raxis_s,
        zaxis_c=setup0.zaxis_c, zaxis_s=setup0.zaxis_s,
        modes=modes, trig=trig, s=setup0.s_full,
    )

    setup = dataclasses.replace(
        setup0,
        phips=prof["phips"], chips=prof["chips"], iotas=prof["iotas"],
        icurv=prof["icurv"], mass=prof["mass"],
        psi_half=prof["psi_half"], psi_edge=prof["psi_edge"],
        phipf=prof["phipf"],
        chipf=prof["chipf"], iotaf=prof["iotaf"], lamscale=prof["lamscale"],
        boundary_R_cos=bR_cos, boundary_R_sin=bR_sin,
        boundary_Z_cos=bZ_cos, boundary_Z_sin=bZ_sin,
        R_cos=state[0], R_sin=state[1], Z_cos=state[2], Z_sin=state[3],
        lambda_cos=state[4], lambda_sin=state[5],
    )
    rt = dataclasses.replace(template, setup=setup)
    rcon0, zcon0 = _constraint_baselines(_initial_state(setup), rt)
    return dataclasses.replace(rt, rcon0=rcon0, zcon0=zcon0)


# ---------------------------------------------------------------------------
# Residual, dof mask, state assembly
# ---------------------------------------------------------------------------


def _edge_mask(cfg: ImplicitConfig) -> SpectralState:
    """1.0 on the fixed R/Z edge spectral row, 0.0 elsewhere (static)."""
    res = cfg.resolution
    mn = int(np.asarray(_static_tables(res)[0].m).size)
    z = np.zeros((res.ns, mn))
    e = z.copy()
    e[-1, :] = 1.0
    mk = lambda a: jnp.asarray(a)  # noqa: E731
    return SpectralState(R_cos=mk(e), R_sin=mk(e), Z_cos=mk(e), Z_sin=mk(e),
                         L_cos=mk(z), L_sin=mk(z))


def _m1_pair_columns(cfg: ImplicitConfig) -> tuple[np.ndarray, np.ndarray]:
    """Signed-packing column indices of the m=1 ``(+n, -n)`` pairs."""
    modes = _static_tables(cfg.resolution)[0]
    m = np.asarray(modes.m, dtype=int)
    n = np.asarray(modes.n, dtype=int)
    index = {(mm, nn): k for k, (mm, nn) in enumerate(zip(m, n))}
    ntor = int(cfg.resolution.ntor)
    pos = np.asarray([index[(1, j)] for j in range(1, ntor + 1)], dtype=int)
    neg = np.asarray([index[(1, -j)] for j in range(1, ntor + 1)], dtype=int)
    return pos, neg


def _fixed_boundary_dof_mask(cfg: ImplicitConfig) -> SpectralState:
    """Exact evolved-dof mask for the fixed-boundary force equations.

    Unlike the coupled free-boundary problem, this support is known from the
    signed mode table alone.  Constructing it avoids two full force passes and
    two reverse sweeps during the first implicit solve at a new resolution.
    ``_dof_mask`` is kept as an independent numerical oracle in the tests.
    """

    res = cfg.resolution
    modes = _static_tables(res)[0]
    m = np.asarray(modes.m, dtype=int)
    n = np.asarray(modes.n, dtype=int)
    shape = (int(res.ns), int(m.size))
    constant = (m == 0) & (n == 0)
    nonconstant = ~constant
    symmetric = not bool(res.lasym)

    def rz(allowed: np.ndarray) -> jax.Array:
        mask = np.broadcast_to(allowed, shape).copy()
        mask[0, :] = allowed & (m == 0)
        mask[-1, :] = False
        return jnp.asarray(mask, dtype=jnp.float64)

    def lam(allowed: np.ndarray) -> jax.Array:
        mask = np.broadcast_to(allowed, shape).copy()
        mask[0, :] = False
        return jnp.asarray(mask, dtype=jnp.float64)

    all_modes = np.ones(m.shape, dtype=bool)
    z_cos = all_modes.copy() if not symmetric else np.zeros_like(all_modes)
    # force_Z_cc(m=1,n=0) is zeroed and the entry comes from p (_held).  The
    # 3-D +/-n combinations are handled by the symmetric projector below;
    # their individual support remains active.
    if cfg.lconm1 and not symmetric:
        z_cos &= ~((m == 1) & (n == 0))
    asymmetric = nonconstant if not symmetric else np.zeros_like(all_modes)
    return SpectralState(
        R_cos=rz(all_modes),
        R_sin=rz(asymmetric),
        Z_cos=rz(z_cos),
        Z_sin=rz(nonconstant),
        L_cos=lam(asymmetric),
        L_sin=lam(nonconstant),
    )


def _dof_projector(cfg: ImplicitConfig, dof_mask: SpectralState) -> Callable:
    """Symmetric idempotent projector onto the evolved-dof subspace.

    Elementwise ``dof_mask`` plus, for ``lconm1`` runs, the m=1 pair
    symmetrization: in the signed packing the released constrained Z force
    obeys ``gc(m=1, +n) = gc(m=1, -n)`` exactly (``force_Z_cs`` zeroed at
    convergence, so both entries gather ``sc/2``), the *antisymmetric*
    combination is a frozen direction, not representable by an entry mask.
    ``P`` therefore averages the ``Z_sin`` pair columns (3D) resp.
    antisymmetrizes ``Z_cos`` (``lasym``, where ``force_Z_cc`` is zeroed and
    the gather is ``(cc +/- ss)/2``).  The mask is pre-equalized on the pair
    columns (see :func:`_dof_mask`), so ``P`` is symmetric and idempotent.
    """
    lconm1 = bool(cfg.lconm1)
    lthreed = int(cfg.resolution.ntor) > 0
    lasym = bool(cfg.resolution.lasym)
    pos, neg = (_m1_pair_columns(cfg) if (lconm1 and lthreed)
                else (np.zeros(0, int), np.zeros(0, int)))

    def P(t: SpectralState) -> SpectralState:
        out = {name: getattr(dof_mask, name) * getattr(t, name)
               for name in _STATE_FIELDS}
        if lconm1 and lthreed and pos.size:
            v = out["Z_sin"]
            sym = 0.5 * (v[:, pos] + v[:, neg])
            out["Z_sin"] = v.at[:, pos].set(sym).at[:, neg].set(sym)
            if lasym:
                v = out["Z_cos"]
                anti = 0.5 * (v[:, pos] - v[:, neg])
                out["Z_cos"] = v.at[:, pos].set(anti).at[:, neg].set(-anti)
        return SpectralState(**out)

    return P


def _holding_m1(fn: Callable) -> Callable:
    """Run ``fn`` with :data:`vmex.core.solver.HOLD_M1` set."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        token = HOLD_M1.set(True)
        try:
            return fn(*args, **kwargs)
        finally:
            HOLD_M1.reset(token)
    return run


def _held(x: SpectralState, rt_p: SolverRuntime, n0: bool = True) -> SpectralState:
    """``x`` with the m=1 constrained family on ``p``'s interior guess, where
    the held host solve leaves it, so the derivative follows the guess.

    ``n0=False`` (free boundary) leaves the lasym ``n = 0`` entry to the
    solve, which releases it as VMEC2000 does.
    """
    res = rt_p.resolution
    if not bool(rt_p.setup.lconm1):
        return x
    return hold_m1_family(x, _initial_state(rt_p.setup), rt_p.modes, lasym=bool(res.lasym), n0=n0)


def _assemble(z: SpectralState, rt_p: SolverRuntime, frozen: SpectralState,
              P: Callable, edge_mask: SpectralState) -> SpectralState:
    """``x = frozen + P(z - frozen) + edge_mask*(boundary(p) - frozen)``,
    with the m=1 constrained family then set from ``p`` (:func:`_held`).

    At ``z = P(x*)`` and the solved parameters this reproduces ``x*``
    exactly; the edge term carries the differentiable boundary dependence
    (``edge_mask`` and the dof subspace are disjoint).
    """
    setup = rt_p.setup
    boundary = dict(R_cos=setup.boundary_R_cos, R_sin=setup.boundary_R_sin,
                    Z_cos=setup.boundary_Z_cos, Z_sin=setup.boundary_Z_sin)
    dz = P(jax.tree.map(lambda a, b: a - b, z, frozen))
    out = {}
    for name in _STATE_FIELDS:
        x = getattr(frozen, name) + getattr(dz, name)
        if name in boundary:
            e = getattr(edge_mask, name)
            x = x + e * (boundary[name][None, :] - getattr(frozen, name))
        out[name] = x
    return _held(SpectralState(**out), rt_p)


def _raw_force_state(
    x: SpectralState,
    rt: SolverRuntime,
    *,
    s: Array | None = None,
    phips: Array | None = None,
    phipf: Array | None = None,
    chips: Array | None = None,
    mass: Array | None = None,
    icurv: Array | None = None,
    rcon0: Array | None = None,
    zcon0: Array | None = None,
    lamscale: Array | None = None,
    scalxc: Array | None = None,
    ns_total: int | None = None,
    axis_closure: bool = True,
    include_edge: bool = False,
) -> SpectralState:
    """Raw force for a full grid or radial segment, optionally keeping the edge."""
    setup = rt.setup
    s = setup.s_full if s is None else s
    phips = setup.phips if phips is None else phips
    phipf = setup.phipf if phipf is None else phipf
    chips = setup.chips if chips is None else chips
    mass = setup.mass if mass is None else mass
    icurv = setup.icurv if icurv is None else icurv
    rcon0 = rt.rcon0 if rcon0 is None else rcon0
    zcon0 = rt.zcon0 if zcon0 is None else zcon0
    R_cos, R_sin, Z_cos, Z_sin = _physical_coefficients(
        x, modes=rt.modes, lthreed=setup.lthreed, lasym=setup.lasym,
        lconm1=setup.lconm1,
    )
    lambda_sin = (
        apply_lambda_axis_closure(
            x.L_sin, modes=rt.modes, ntor=rt.resolution.ntor
        )
        if axis_closure else x.L_sin
    )
    geometry = real_space_geometry(
        R_cos=R_cos, R_sin=R_sin, Z_cos=Z_cos, Z_sin=Z_sin,
        lambda_cos=apply_lambda_cos_axis_closure(x.L_cos, modes=rt.modes) if axis_closure else x.L_cos,
        lambda_sin=lambda_sin, modes=rt.modes,
        trig=rt.trig, s=s, axis_closure=axis_closure,
        odd_m_scaling=scalxc,
    )
    jacobian = half_mesh_jacobian(geometry, s=s)
    metrics = metric_elements(geometry, s=s)
    fields = magnetic_fields(
        geometry=geometry, jacobian=jacobian, metrics=metrics, trig=rt.trig,
        s=s, phips=phips, phipf=phipf, chips=chips, signgs=setup.signgs,
        gamma=rt.gamma, mass=mass, lamscale=lamscale, ncurr=setup.ncurr,
        enclosed_current=icurv,
    )
    tcon = constraint_scaling(
        tcon0=rt.tcon0, geometry=geometry, jacobian=jacobian,
        total_pressure=fields.total_pressure, trig=rt.trig, s=s,
        ns_total=ns_total,
    )
    forces = mhd_forces(
        geometry=geometry, jacobian=jacobian, metrics=metrics, fields=fields,
        R_cos=R_cos, R_sin=R_sin, Z_cos=Z_cos, Z_sin=Z_sin,
        modes=rt.modes, trig=rt.trig, s=s, phipf=phipf, tcon=tcon,
        signgs=setup.signgs, rcon0=rcon0, zcon0=zcon0,
    )
    if include_edge and rt.lfreeb:
        # Match solver._force_pipeline's free-boundary forces.f edge term.
        # ``include_edge`` alone only keeps the terminal spectral row; it does
        # not add the NESTOR total-pressure force that makes coils observable.
        presf_ns = jnp.asarray(rt.presf_ns_scale) * fields.pressure[-1]
        gcon_edge = jnp.asarray(rt.bsqvac_edge) + presf_ns
        r1_edge = geometry.R_even[-1] + geometry.R_odd[-1]
        rbsq = gcon_edge * r1_edge / setup.hs
        ru0, zu0 = geometry.theta_derivatives_full(s)
        forces = dataclasses.replace(
            forces,
            force_R_even=jnp.asarray(forces.force_R_even).at[-1].add(
                zu0[-1] * rbsq),
            force_R_odd=jnp.asarray(forces.force_R_odd).at[-1].add(
                zu0[-1] * rbsq),
            force_Z_even=jnp.asarray(forces.force_Z_even).at[-1].add(
                -ru0[-1] * rbsq),
            force_Z_odd=jnp.asarray(forces.force_Z_odd).at[-1].add(
                -ru0[-1] * rbsq),
        )
    spectral = spectral_mhd_forces(
        forces, mpol=rt.resolution.mpol, ntor=rt.resolution.ntor,
        trig=rt.trig, include_edge=include_edge,
    )
    if rt.lforbal:
        _, _, factor_R, factor_Z = _radial_coefficients(rt, geometry, jacobian, fields)
        spectral = _balance_m1(spectral, rt, fields, factor_R, factor_Z)
    released = zero_m1_z_force(
        m1_residue_rotation(spectral, lconm1=setup.lconm1),
        jnp.asarray(True),
    )
    return _force_to_state(
        scalxc_scale_force(released, s=s, scaling=scalxc), rt
    )


def _raw_residual_segment(
    x: SpectralState,
    rt: SolverRuntime,
    start: Array,
    *,
    axis_closure: bool = False,
    include_edge: bool = False,
) -> SpectralState:
    """Evaluate the nonlinear raw-force chain on exactly three surfaces.

    ``x`` contains constrained coefficients for global rows
    ``start:start+3``. Only the small radial profiles and constraint
    baselines are sliced from ``rt``; every angular nonlinear temporary has
    leading dimension three. Set ``axis_closure`` only for ``start == 0``.
    """
    take = lambda a: jax.lax.dynamic_slice_in_dim(a, start, 3, axis=0)  # noqa: E731
    setup = rt.setup
    return _raw_force_state(
        x, rt, s=take(setup.s_full), phips=take(setup.phips),
        phipf=take(setup.phipf), chips=take(setup.chips),
        mass=take(setup.mass), icurv=take(setup.icurv),
        rcon0=take(rt.rcon0), zcon0=take(rt.zcon0),
        lamscale=setup.lamscale, scalxc=take(setup.scalxc),
        ns_total=rt.resolution.ns, axis_closure=axis_closure,
        include_edge=include_edge,
    )


def residual_fn(cfg: ImplicitConfig, frozen: SpectralState,
                dof_mask: SpectralState,
                formulation: str = "preconditioned") -> Callable:
    """Return the implicit residual ``F(z, params) -> masked force pytree``.

    ``formulation="preconditioned"`` (default, used by the adjoint): the
    self-consistently preconditioned ``gc`` of a fresh
    :func:`evaluate_forces` pass, see the module docstring for why its
    implicit gradients coincide with the raw formulation.
    ``formulation="raw"``: the un-preconditioned (``scalxc``-scaled, m=1
    rotated/zeroed) spectral force, same root, same gradients, but the
    adjoint GMRES then runs without preconditioning (diagnostic only).
    """
    if formulation == "preconditioned":

        def F(z: SpectralState, params: ImplicitParams) -> SpectralState:
            return _preconditioned_residual_lane(z, params, frozen,
                                                 dof_mask, cfg)

        return F

    if formulation != "raw":
        raise ValueError(f"unknown formulation {formulation!r}")

    edge_mask = _edge_mask(cfg)
    P = _dof_projector(cfg, dof_mask)

    def F_raw(z: SpectralState, params: ImplicitParams) -> SpectralState:
        rt_p = runtime_from_params(params, cfg)
        x = _assemble(z, rt_p, frozen, P, edge_mask)
        return P(_raw_force_state(x, rt_p))

    return F_raw


# The residual stays under jax.jit so its linearization compiles as one
# reusable XLA sub-computation instead of being re-inlined into the enclosing
# jax.grad/jacrev program (the implicit-gradient memory peak is XLA *compile*
# working set). Module scope with ``cfg`` static and the per-solve arrays as
# arguments is what makes the executable REUSABLE: the previous per-call
# ``@jax.jit`` closure was a fresh function object baking ``frozen`` and the
# dof mask in as constants, so every trial boundary of an optimization
# campaign recompiled it -- five compilations and several seconds of every
# steady-state campaign step in the F7 baseline.
@functools.partial(jax.jit, static_argnames=("cfg",))
def _preconditioned_residual_lane(z: SpectralState, params: ImplicitParams,
                                  frozen: SpectralState,
                                  dof_mask: SpectralState,
                                  cfg: ImplicitConfig) -> SpectralState:
    edge_mask = _edge_mask(cfg)
    P = _dof_projector(cfg, dof_mask)
    rt_p = runtime_from_params(params, cfg)
    x = _assemble(z, rt_p, frozen, P, edge_mask)
    gc, _, _ = evaluate_forces(x, rt_p)
    return P(gc)


def _dof_mask(x_star: SpectralState, rt: SolverRuntime,
              cfg: ImplicitConfig, seed: int = 0, *,
              evaluator: Callable[[SpectralState], SpectralState] | None = None,
              fixed_edge: bool = True) -> SpectralState:
    """Evolved-dof mask from the structural zero patterns of ``gc``.

    Host-side, once per forward solve.  A dof is an entry where (a) the
    residual can respond (row support: ``gc`` nonzero at a generically
    perturbed state, structural zeros stay exactly ``0.0`` in floating
    point) and (b) the residual depends on the entry (column support: one
    VJP of ``gc`` with a random cotangent).  ``evaluator`` defaults to the
    fixed-boundary force map.  The free-boundary implicit path supplies its
    NESTOR-coupled map and sets ``fixed_edge=False`` so the R/Z edge joins
    the evolved state.  This excludes, exactly: the fixed R/Z edge row when
    requested, the structurally zero
    families of symmetric runs, the released m=1 constrained Z combinations
    (zeroed force at convergence) and the lambda axis row (overwritten by the
    ``totzsp`` axis closure, so no equation depends on it).
    """
    rng = np.random.default_rng(seed)
    scale = max(float(max(np.max(np.abs(np.asarray(getattr(x_star, f))), initial=0.0)
                          for f in _STATE_FIELDS)), 1.0)

    if evaluator is None:
        def force_map(x):
            return evaluate_forces(x, rt)[0]

        def evaluate(x):
            gc, _, diag = evaluate_forces(x, rt)
            return gc, bool(np.asarray(diag.jacobian_sign_changed))
    else:
        force_map = evaluator

        def evaluate(x):
            gc = force_map(x)
            # A custom coupled map may not expose geometry diagnostics;
            # non-finiteness is the conservative invalid-geometry gate.
            invalid = not all(
                bool(np.all(np.isfinite(np.asarray(leaf))))
                for leaf in jax.tree.leaves(gc)
            )
            return gc, invalid

    def perturbed(k, eps):
        r = np.random.default_rng(seed + k)
        return jax.tree.map(
            lambda a: jnp.asarray(np.asarray(a) + eps * scale
                                  * r.standard_normal(np.shape(a))), x_star)

    gc_fn = force_map

    rows = jax.tree.map(lambda a: np.zeros(np.shape(a), dtype=bool), x_star)
    cols = jax.tree.map(lambda a: np.zeros(np.shape(a), dtype=bool), x_star)
    for k in range(2):
        # A perturbation that flips the Jacobian-sign flag suppresses the
        # bcovar cache refresh (faclam etc. stay zero) and corrupts the zero
        # patterns; shrink until the flag stays clear.
        for eps in (1e-7, 1e-9, 1e-11, 0.0):
            xp = perturbed(k, eps)
            gc, flipped = evaluate(xp)
            if not flipped:
                break
        else:  # pragma: no cover - converged state must have a valid Jacobian
            raise RuntimeError("Jacobian sign flag set at the converged state")
        rows = jax.tree.map(lambda r, g: r | (np.asarray(g) != 0.0), rows, gc)
        _, vjp = jax.vjp(gc_fn, xp)
        ct = jax.tree.map(
            lambda a: jnp.asarray(rng.standard_normal(np.shape(a))), x_star)
        g = vjp(ct)[0]
        cols = jax.tree.map(lambda c, gg: c | (np.asarray(gg) != 0.0), cols, g)

    edge = _edge_mask(cfg) if fixed_edge else jax.tree.map(jnp.zeros_like, x_star)
    mask_np = jax.tree.map(
        lambda r, c, e: (r & c & (np.asarray(e) == 0.0)).astype(np.float64),
        rows, cols, edge)
    # Equalize the m=1 pair columns so the pair projector commutes with the
    # mask (see _dof_projector); the pairs share one force value, so their
    # supports coincide structurally anyway.
    if cfg.lconm1 and int(cfg.resolution.ntor) > 0:
        pos, neg = _m1_pair_columns(cfg)
        for name in ("Z_sin",) + (("Z_cos",) if cfg.resolution.lasym else ()):
            arr = getattr(mask_np, name)
            both = arr[:, pos] * arr[:, neg]
            arr[:, pos] = both
            arr[:, neg] = both
    return jax.tree.map(jnp.asarray, mask_np)


# ---------------------------------------------------------------------------
# Forward solve (opaque host solver behind pure_callback) + custom VJP
# ---------------------------------------------------------------------------


# cfg -> last converged SpectralState
_HOT_CACHE: weakref.WeakKeyDictionary[ImplicitConfig, SpectralState] = \
    weakref.WeakKeyDictionary()

# cfg -> (params-bytes key, SolveResult): one-entry memo of the LAST solve.
# scipy trust-region drivers evaluate jac(x) at exactly the x that fun(x)
# just converged (DESC's ``_update_equilibrium``/``f_where_x`` pattern), so
# this removes one full equilibrium solve per accepted iterate.
_LAST_SOLVE: weakref.WeakKeyDictionary[ImplicitConfig, tuple[bytes, SolveResult]] = \
    weakref.WeakKeyDictionary()

# cfg -> params-bytes key of the last solve when a warm seed produced it.
_SEEDED_SOLVE: weakref.WeakKeyDictionary[ImplicitConfig, bytes] = \
    weakref.WeakKeyDictionary()

# cfg -> one-shot SpectralState seed for the NEXT host solve:
# the optimizer's trial evaluation deposits the DESC-style first-order
# perturbation prediction ``x_ref + sum_j (dx)_j dz_j`` (arXiv:2203.15927,
# ``eq.perturb`` before ``eq.solve``) right before the solve that consumes
# (pops) it.  A missing/failed seed falls back silently to the plain
# ``_HOT_CACHE`` hot restart — only the initial guess changes, never the
# fixed point.
# cfg -> the GPU its last seeded trial solve ran on (its state returns to the CPU).
_TRIAL_GPU: weakref.WeakKeyDictionary[ImplicitConfig, Any] = weakref.WeakKeyDictionary()

_PERTURB_SEED: weakref.WeakKeyDictionary[ImplicitConfig, SpectralState] = \
    weakref.WeakKeyDictionary()

# cfg -> cumulative effort counters of a config, surfaced as ``solve_stats``
# (``optimize.least_squares`` results, ``VmecProblem.evaluate`` diagnostics)
# and ``OptimizationRecord.counters``.  Memo hits are excluded.  ``solves`` and
# ``iterations`` are host forward solves and their descent iterations;
# ``refinements``, ``refinement_steps`` and ``refinement_krylov_iterations``
# the fixed-point anchor; ``jacobians``, ``jacobian_columns`` and
# ``jacobian_krylov_iterations`` the host residual-Jacobian lanes (certifier
# GMRES iterations summed over columns); ``adjoints`` and
# ``adjoint_krylov_iterations`` host-eager reverse adjoints;
# ``adjoint_certificate_fallbacks`` counts the adjoints that a cheaper
# operator failed to certify and that were finished on the exact transpose,
# so a lane silently sliding back to the general Krylov cost is visible in
# the record rather than only in the wall time.  ``block_factorizations`` counts
# the raw block-band factorizations performed on the host, ``block_bands_reused``
# the Jacobian requests served by the previous bands and ``block_bands_rejected``
# those that had bands to reuse but moved past the tolerance or the parameters.  These counters key on the
# solve, not on the adjoint lane: :func:`_canonical_config` deliberately
# shares one config per content, and the free-boundary adjoint solver is a
# property of the caller's configuration rather than of the solve, so a
# process that runs two lanes over one deck accumulates both into the same
# entry.  Read the fallback count as "is this solve falling back", and take
# differences around a lane when comparing lanes in one process.
# ``<part>_seconds``
# is host wall time exclusive of nested parts (compilation inside a part
# included).  Every count is read from a value the host already receives.  An
# adjoint traced into a compiled program runs an unobservable number of times,
# so from that trace on the three adjoint entries are ``None``, never a
# zero standing in for unknown.
_SOLVE_STATS: weakref.WeakKeyDictionary[ImplicitConfig, dict[str, Any]] = \
    weakref.WeakKeyDictionary()
_COUNTERS = ("solves", "iterations", "solve_seconds", "refinements",
             "refinement_steps", "refinement_krylov_iterations",
             "refinement_factorizations",
             "refinement_seconds", "jacobians", "jacobian_columns",
             "jacobian_krylov_iterations", "jacobian_seconds", "adjoints",
             "adjoint_krylov_iterations", "adjoint_seconds",
             "adjoint_certificate_fallbacks", "anchors", "anchor_steps",
             "anchor_krylov_iterations", "anchor_factorizations",
             "anchor_seconds", "abandoned_rungs", "block_factorizations",
             "block_bands_reused", "block_bands_rejected", "cold_retries")
# Beside the counters, ``anchor_residual`` holds ``|F|`` of the latest
# refined state (see :func:`_anchor_certified`).
# Nested-time accumulators of the open ``_timed`` sections.  Host callbacks run
# while their caller waits, so one process-wide stack nests correctly.
_OPEN_SECTIONS: list[float] = []


def _count(cfg: ImplicitConfig, **increments: float) -> None:
    """Add to the counters of ``cfg``; an entry that is ``None`` stays unknown."""
    stats = _SOLVE_STATS.setdefault(cfg, dict.fromkeys(_COUNTERS, 0))
    for key, value in increments.items():
        if stats.get(key, 0) is not None:
            stats[key] = stats.get(key, 0) + value


def _mark_compiled_adjoint(cfg: ImplicitConfig) -> None:
    """An adjoint traced into a compiled program: its counts are unknown."""
    _SOLVE_STATS.setdefault(cfg, dict.fromkeys(_COUNTERS, 0)).update(
        adjoints=None, adjoint_krylov_iterations=None, adjoint_seconds=None)


@contextlib.contextmanager
def _timed(cfg: ImplicitConfig, part: str):
    """Charge the block's host wall time, minus nested sections, to ``part``."""
    _OPEN_SECTIONS.append(0.0)
    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - started
        nested = _OPEN_SECTIONS.pop()
        if _OPEN_SECTIONS:
            _OPEN_SECTIONS[-1] += elapsed
        _count(cfg, **{f"{part}_seconds": elapsed - nested})

# Single-slot relay for typed host exceptions (module docstring, "Zero-crash
# typed errors through the callback"): ``_host_solve_and_mask`` deposits the
# :class:`VmecError` it caught right before raising the short sentinel, and
# ``_callback_solve`` pops and re-raises it.  Host callbacks are serialized
# per solve, so one slot cannot race.
_HOST_ERROR: list[VmecError] = []

# Last recoverable error for the status-returning optimization lane.  This is
# diagnostic state only; numerical callback outputs are deterministic functions
# of their inputs and never read this mapping.
_LAST_STATUS_ERROR: weakref.WeakKeyDictionary[ImplicitConfig, Exception] = \
    weakref.WeakKeyDictionary()

# cfg -> (params-bytes key, refined state, missed): one-entry memo mirroring
# _LAST_SOLVE, so the fun(x)-then-jac(x) pattern that already skips the second
# equilibrium solve also skips the second frozen-residual measurement.
# ``missed`` marks an anchor that ended above ``refine_tol``.
_LAST_REFINED: weakref.WeakKeyDictionary[
    ImplicitConfig, tuple[bytes, SpectralState, bool]] = weakref.WeakKeyDictionary()

# cfg -> (params key, evolved iterate, bands) of the latest block factorization
# (see _BANDS_REUSE_TOL).
_LAST_BANDS: weakref.WeakKeyDictionary[
    ImplicitConfig, tuple[bytes, np.ndarray, tuple]] = weakref.WeakKeyDictionary()

# cfg -> worker threads for the colored probes of its block factorization (None: automatic).
_PROBE_WORKERS: weakref.WeakKeyDictionary[ImplicitConfig, int | None] = weakref.WeakKeyDictionary()

# cfg -> whether its latest _refined_state call stopped at _REFINE_FAR_STALL.
_ANCHOR_STALLED: dict[int, bool] = {}

# Last accepted refinement displacement. At a nearby parameter point it is
# only an initial guess: an exact residual check guards its use, and failure
# to reach the requested tolerance replays the established path from scratch.
_LAST_REFINEMENT_CORRECTION: weakref.WeakKeyDictionary[
    ImplicitConfig, SpectralState] = weakref.WeakKeyDictionary()


def _params_key(params: ImplicitParams) -> bytes:
    return b"".join(np.asarray(leaf, dtype=np.float64).tobytes()
                    for leaf in jax.tree.leaves(params))


def _fsq(result) -> float:
    total = float(result.fsqr) + float(result.fsqz) + float(result.fsql)
    return total if np.isfinite(total) else np.inf


@_holding_m1
def _host_solve(cfg: ImplicitConfig, params: ImplicitParams) -> SolveResult:
    key = _params_key(params)
    hit = _LAST_SOLVE.get(cfg)
    if hit is not None and hit[0] == key:
        _PERTURB_SEED.pop(cfg, None)  # already solved: drop the stale seed
        return hit[1]
    inp2 = input_with_params(cfg.inp, params)
    hot = _HOT_CACHE.get(cfg) if cfg.hot_restart else None
    perturb = _PERTURB_SEED.pop(cfg, None) if cfg.hot_restart else None

    def solver_device(init):
        # The pure_callback running this solve pins JAX to the CPU, where
        # device="auto" stands down, so a GPU box ran every trial solve on the
        # CPU.  A seeded solve takes the GPU auto picks outside a callback:
        # the seed's own GPU, else the last trial's, else the config's, else the first.
        # An explicit device="cpu" keeps every rung on the CPU.
        if getattr(cfg, "forward_device", None) is not None:
            return cfg.forward_device
        if (init is None or _GPU_FULL_SEEN or jax.default_backend() != "gpu"
                or recommended_device(cfg.resolution) != "gpu"):
            return AUTO
        homes = [d for leaf in jax.tree.leaves(init) if isinstance(leaf, jax.Array)
                 for d in leaf.devices()] + [_TRIAL_GPU.get(cfg), getattr(cfg, "device", None)]
        return next((d for d in homes if getattr(d, "platform", "cpu") == "gpu"),
                    jax.local_devices(backend="gpu")[0])

    if cfg.multigrid:
        # VmecInput gives NS_ARRAY, FTOL_ARRAY and NITER_ARRAY one length.
        ns_arr = np.asarray(inp2.ns_array)
        ftol_arr = np.asarray(inp2.ftol_array, dtype=float).copy()
        ftol_arr[-1] = cfg.ftol
        niter_arr = np.asarray(inp2.niter_array)

        def run(init, device):
            # A warm seed already has the radial resolution the coarse rungs
            # exist to build, so start at the first rung it does not exceed,
            # as a restart file does (skip_ladder_rungs).  Rerunning the
            # ladder from a seed resampled down to the coarsest grid costs a
            # full cold solve per trial.
            first = 0 if init is None else skip_ladder_rungs(
                ns_arr, int(init.R_cos.shape[0]))
            # NITER-exhausted final stages still return a usable (penalized)
            # state, matching the optimize.least_squares trial-solve policy
            # (VMEC2000 behaves the same way).
            return solve_multigrid(
                inp2, ns_array=ns_arr[first:], ftol_array=ftol_arr[first:],
                niter_array=niter_arr[first:], mode=cfg.mode,
                lconm1=cfg.lconm1, raise_on_max_iterations=False,
                initial_state=init, use_fft=False, device=device)
    else:
        run = lambda init, device: solve(  # noqa: E731
            inp2, cfg.resolution, ftol=cfg.ftol,
            max_iterations=cfg.max_iterations, mode=cfg.mode,
            lconm1=cfg.lconm1, initial_state=init, use_fft=False,
            device=device)

    def placed(init):
        device = solver_device(init)
        if getattr(device, "platform", "cpu") != "gpu":
            return run(init, device)
        try:
            trial = run(init, device)
        except Exception as error:  # a GPU filled by another process
            if not any(word in str(error) for word in _GPU_FULL):
                raise
            _GPU_FULL_SEEN.append(True)
            return run(init, AUTO)
        _TRIAL_GPU[cfg] = device
        # The refinement and adjoint expect the state where auto leaves it.
        home = _placement_device(AUTO, cfg.resolution)
        return dataclasses.replace(trial, state=_put_numeric_leaves(trial.state, home))

    # Seed ladder: perturbation prediction -> plain hot restart -> cold.
    # A bad warm seed must not fail the trial (only the initial guess is at
    # stake — every rung converges to the same fixed point), whether it
    # raises or merely exhausts the iteration budget; the least-residual
    # attempt is kept.  Once a rung has exhausted its budget, a later rung
    # must clearly outpace it (_rung_probe) or is abandoned, and two
    # budget-limited rungs end the ladder: they agree the trial is slow, not
    # badly seeded, and the cold rung would retrace the same path.
    attempts = [s for s in (perturb, hot) if s is not None] + [None]
    result = reference = None
    limited = 0
    with _timed(cfg, "solve"):
        for k, init in enumerate(attempts):
            token = STOP_HOOK.set(
                None if reference is None else _rung_probe(reference))
            try:
                trial = placed(init)
            except VmecError:
                if k == len(attempts) - 1 and result is None:
                    _LAST_REFINEMENT_CORRECTION.pop(cfg, None)
                    raise
                continue
            finally:
                STOP_HOOK.reset(token)
            if result is None or _fsq(trial) < _fsq(result):
                result, seeded = trial, init is not None
            if bool(result.converged):
                break
            history = np.asarray(trial.fsq_history)[:, :3].sum(axis=1)
            if reference is None and history.size:
                reference = np.fmin.accumulate(history)
            limited += 1
            if limited == 2:
                _count(cfg, abandoned_rungs=len(attempts) - k - 1)
                break
        if cfg.hot_restart and bool(result.converged):
            _HOT_CACHE[cfg] = result.state
        _LAST_SOLVE[cfg] = (key, result)
        if seeded:
            _SEEDED_SOLVE[cfg] = key
        else:
            _SEEDED_SOLVE.pop(cfg, None)
        _count(cfg, solves=1, iterations=int(result.iterations))
    return result


#: Probe of a later seed-ladder rung after one exhausted its budget: by this
#: fraction of the budget it must have reached a best ``fsqr + fsqz + fsql``
#: _RUNG_PROBE_GAIN below the exhausted rung's best at the same iteration,
#: or it stops.  On 60 QA trials (mpol = ntor = 5, ns = 31) no later rung
#: rescued a trial whose first rung exhausted 5500 iterations: hot and cold
#: rungs retraced it to 0.1 decade, and a rejected trial cost three budgets.
_RUNG_PROBE_FRACTION = 0.2
_RUNG_PROBE_GAIN = 10.0


def _rung_probe(reference: np.ndarray):
    """``STOP_HOOK`` predicate abandoning a rung that trails ``reference``."""
    at = max(1, int(_RUNG_PROBE_FRACTION * reference.size))

    def stop(carry) -> bool:
        if int(carry.iteration) < at or carry.trajectory.shape[0] < reference.size:
            return False
        best = np.asarray(carry.trajectory)[:at, 1:4].sum(axis=1).min()
        return not best * _RUNG_PROBE_GAIN < reference[at - 1]

    return stop


#: Newton budget for :func:`_refined_state`.  The first step recovers only the
#: linear part of the displacement, so a converged refinement takes two
#: (measured on ``basic_non_stellsym_simsopt``: 2.7e-07 -> 2.7e-08 -> 1.3e-14);
#: the third absorbs a non-monotone first step (``up_down_asymmetric_tokamak``).
_REFINE_MAX_STEPS = 3

#: Inexact-Newton forcing term for the refinement's Krylov solves.  The step
#: only has to land ``|F|`` under ``refine_tol``; tightening it to
#: ``adjoint_tol`` costs ~5x the Krylov work and moves the refined state by
#: 4e-10 — far below the 1.8e-03 displacement being recovered.
_REFINE_FORCING = 1.0e-6

#: GCROT cycle budget per refinement step.  A refinement is an optional
#: accuracy gain, so a step that will not land is abandoned early rather than
#: spending the adjoint's full ``adjoint_maxiter`` on it: 20 cycles is ~2.5x
#: the worst landing measured across the gradient decks.
_REFINE_MAX_RESTARTS = 20

#: Refinement stops after a step whose Krylov solve kept fewer than three
#: digits (final relative residual above this) and did not lower ``|F|``:
#: such a correction is not an inexact Newton direction, and later steps
#: from it only wander.  A solve with three digits whose ``|F|`` rises is a
#: Newton step outside its quadratic region and is continued.  Two measured
#: decks (`newton_finish_arms_20260913.json <https://github.com/uwplasma/VMEX/blob/07a47279d5cea819bb23c5329fab7f14cced2456/benchmarks/newton_finish_arms_20260913.json>`_): the benchmark seed
#: deck (mpol = ntor = 5) stalls at 4.2e-3 and is stopped; QA_lowres
#: (mpol = ntor = 8) reaches 5.2e-5, raises ``|F|`` and certifies two steps later.
_REFINE_MIN_PROGRESS = 1.0e-3

#: Further refinement passes, each restarted (and refactorized) from the best
#: iterate of the previous one, while a pass still lowers ``|F|`` but misses
#: ``refine_tol``.  Measured on an exact integer-family NS=65 deck (TCON0=0):
#: the host state 5.5e-07 refines to 1.2e-07 in one pass (its first full step
#: overshoots), and a second pass from there reaches 6.2e-14 in three steps.
_REFINE_RESTARTS = 2

#: Newton steps through one raw block factorization, taken before the Krylov
#: steps above.  The raw force Jacobian is exactly block tridiagonal in
#: radius, so its factorization is the natural 2-D preconditioner (VMEC2000's
#: ``precon2d``): on the single-stage example deck two steps with one or two
#: GMRES iterations each reach ``refine_tol`` from the descent's stopping
#: point, where the Krylov steps take about 2,000 iterations.
_REFINE_BLOCK_MAX_STEPS = 6

#: GMRES iterations per block-preconditioned step.  A step that needs more is
#: outside the factorization's basin; the Krylov steps then take over.
_REFINE_BLOCK_MAX_ITERATIONS = 50

#: A block step lowering ``|F|`` by less than this factor counts as stalled;
#: two stalled steps in a row, or one past ``refine_tol``, end the Newton phase.
_REFINE_BLOCK_STALL = 0.1

#: A block phase ending above this multiple of ``refine_tol`` is far outside
#: Newton's basin: the Krylov fallback is skipped and the state is returned
#: unrefined and flagged, so the status lane rejects the trial (status 3)
#: instead of differentiating an uncertified point.  On the single-stage
#: example's first trial the block phase ends at |F| ~ 3e6 and the Krylov
#: steps it replaced spent ~20 s to end at 3e4, still 14 decades short.
_REFINE_FAR_STALL = 1.0e6


#: ``ftol`` the host solve is resumed to when the block finish cannot certify
#: the state.  On ``nfp2_QA`` (ns 31, ``ftol`` 1e-12) the Newton steps cannot
#: cross a flat valley of the residual: ``|F|`` 1.2e-06 goes to 8e-04 after one
#: exact step and no iterate beats the start, so the Krylov replay spends
#: 2,100 iterations (3.5-4.4 s) to return the host state unchanged.  Resuming
#: the descent takes 2,000 iterations (1.4 s) to ``|F|`` 1.3e-07, which the
#: block finish certifies at nearby points (2.9e-11) and which is ten times
#: closer to the root where it does not.
_REFINE_RESUME_FTOL = 1.0e-14

#: The resumed solve may spend this multiple of the host solve's iterations
#: (``nfp2_QA``: 183 and 2,034, a factor 11) before the Krylov replay takes over.
_REFINE_RESUME_BUDGET = 20

#: Floor of that budget: a hot-restarted solve takes few iterations (25 at a
#: shift of 1e-6) but the resume still needs about 2,000, and a budget of 500
#: made the gradient slower than the Krylov replay alone (68 s against 52 s).
_REFINE_RESUME_MIN_ITERATIONS = 4000


def _anchor_residual(cfg: ImplicitConfig, params: ImplicitParams,
                     state: SpectralState, dof_mask: SpectralState) -> float:
    """``|F(P(state))|`` with ``state`` as its own frozen state."""
    state, params, dof_mask = commit_to_single_device((state, params, dof_mask))
    F = residual_fn(cfg, state, dof_mask)
    return float(_tree_norm(F(_dof_projector(cfg, dof_mask)(state), params)))


def _anchor_certified(cfg: ImplicitConfig, params: ImplicitParams,
                      state: SpectralState, dof_mask: SpectralState):
    """Whether ``state`` is a root the implicit derivative holds at, or ``None``.

    ``None`` when refinement is off (``refine_tol`` infinite).  Otherwise the
    traceable test ``|F(P(state))| <= refine_tol`` of :func:`_anchor_residual`:
    a state above it gets NaN tangents, not a derivative of another point.
    """
    if not np.isfinite(cfg.refine_tol):
        return None
    F = residual_fn(cfg, state, dof_mask)
    return _tree_norm(F(_dof_projector(cfg, dof_mask)(state), params)) <= cfg.refine_tol


def _nan_unless(certified, tree):
    """``tree`` where ``certified`` holds (``None``: always), NaN elsewhere."""
    if certified is None:
        return tree
    return jax.tree.map(lambda a: jnp.where(certified, a, jnp.nan), tree)


@_holding_m1
def _resumed_refinement(cfg: ImplicitConfig, params: ImplicitParams,
                        state: SpectralState, dof_mask: SpectralState,
                        iterations: int) -> SpectralState | None:
    """Block-refine ``state`` after resuming its host solve to ``_REFINE_RESUME_FTOL``.

    ``None`` when the resumed solve fails or exhausts its budget, so the caller
    replays the Krylov refinement from ``state``.
    """
    try:
        result = solve(
            input_with_params(cfg.inp, params), cfg.resolution,
            ftol=_REFINE_RESUME_FTOL,
            max_iterations=min(cfg.max_iterations, max(
                _REFINE_RESUME_MIN_ITERATIONS, _REFINE_RESUME_BUDGET * iterations)),
            mode=cfg.mode, lconm1=cfg.lconm1, initial_state=state,
            use_fft=False, device=AUTO)
    except VmecError:
        return None
    if not bool(result.converged):
        return None
    return _refined_state(cfg, params, result.state, dof_mask, krylov=False)


def _refine_fixed_point(cfg: ImplicitConfig, params: ImplicitParams,
                        state: SpectralState,
                        dof_mask: SpectralState) -> SpectralState:
    """Memoized :func:`_refined_state` (see ``_LAST_REFINED``)."""
    key = _params_key(params)
    hit = _LAST_REFINED.get(cfg)
    if hit is None or hit[0] != key:
        with _timed(cfg, "refinement"):
            _count(cfg, refinements=1)
            guess = _LAST_REFINEMENT_CORRECTION.get(cfg)
            if guess is not None:  # an earlier call may have run on another device
                guess = jax.device_put(guess, next(iter(jax.tree.leaves(state)[0].devices())))
            solved = _LAST_SOLVE.get(cfg)
            resume = (_REFINE_BLOCK_MAX_STEPS > 0 and _REFINE_RESUME_FTOL < cfg.ftol
                      and solved is not None and solved[0] == key
                      and bool(solved[1].converged))
            # A converged solve whose block finish misses is resumed to a
            # tighter ftol before the Krylov replay is paid for.
            refined = _refined_state(
                cfg, params, state, dof_mask, initial_correction=guess,
                krylov=not resume)
            stalled = _ANCHOR_STALLED.pop(id(cfg), False)
            missed = (_anchor_residual(cfg, params, refined, dof_mask)
                      if resume and not stalled else 0.0)
            if missed > cfg.refine_tol:
                resumed = _resumed_refinement(
                    cfg, params, state, dof_mask, int(solved[1].iterations))
                if resumed is not None and _anchor_residual(
                        cfg, params, resumed, dof_mask) < missed:
                    refined = resumed
                else:
                    refined = _refined_state(
                        cfg, params, state, dof_mask, initial_correction=guess)
                    stalled = _ANCHOR_STALLED.pop(id(cfg), False)
            correction = jax.tree.map(jnp.subtract, refined, state)
            correction_norm = float(_tree_norm(correction))
            residual = _anchor_residual(cfg, params, refined, dof_mask)
            _SOLVE_STATS[cfg]["anchor_residual"] = residual
        if not stalled and np.isfinite(correction_norm) and correction_norm > 0.0:
            _LAST_REFINEMENT_CORRECTION[cfg] = correction
        else:
            _LAST_REFINEMENT_CORRECTION.pop(cfg, None)
        hit = (key, refined, stalled or not residual <= cfg.refine_tol)
        _LAST_REFINED[cfg] = hit
    return hit[1]


# One staged Newton refinement step per config (the ``_adjoint_gcrot_core``
# argument): module scope with ``cfg`` static and the per-call state/params
# as traced arguments is what makes the executable REUSABLE.  The previous
# host-eager step re-linearized ``F`` per call and handed ``solvax.gcrot`` a
# fresh closure over that call's residuals, so the ``lax.while_loop`` it
# stages missed the compile cache on every trial boundary — one measured
# ``jit(while)`` recompile per optimizer evaluation — and the remaining ops
# dispatched one primitive at a time: 5.7-8.6 s of every 11-14 s smoke-mode
# QA_optimization evaluation was this eager refinement.
@functools.partial(jax.jit, static_argnames=("cfg",))
def _refine_step_core(z: SpectralState, fz: SpectralState,
                      params: ImplicitParams, frozen: SpectralState,
                      dof_mask: SpectralState, cfg: ImplicitConfig):
    """Staged inexact-Newton step; returns ``(z, F(z), |F(z)|, its, linear)``.

    Linearizes the preconditioned residual at ``z``, runs the same
    GCROT(m, k) solve as the eager :func:`_adjoint_solve_gcrot` lane with
    the refinement's forcing term and cycle budget (best-effort: the host
    caller in :func:`_refined_state` applies the acceptance policy on the
    concrete residual norm and the solve's final relative residual
    ``linear``, so convergence is never enforced here), and evaluates the
    residual at the stepped iterate inside the same executable.
    """
    F = residual_fn(cfg, frozen, dof_mask)
    _, jvp = _linearize_with_gpu_workaround(lambda t: F(t, params), z, device=cfg.device)
    b_flat, unravel = ravel_pytree(fz)
    n = int(b_flat.shape[0])
    m = min(int(cfg.adjoint_gcrot_m), n)
    k = min(int(cfg.adjoint_gcrot_k), n)

    def matvec(v):
        return ravel_pytree(jvp(unravel(v)))[0]

    sol = _solvax_gcrot(
        matvec, b_flat, rtol=_REFINE_FORCING, atol=0.0, m=m, k=k,
        max_restarts=_REFINE_MAX_RESTARTS)
    z_new = jax.tree.map(jnp.subtract, z, unravel(sol.x))
    fz_new = F(z_new, params)
    return (z_new, fz_new, _tree_norm(fz_new), sol.iterations,
            sol.residual_norm / jnp.linalg.norm(b_flat))


def _refine_step(cfg: ImplicitConfig, params: ImplicitParams,
                 frozen: SpectralState, dof_mask: SpectralState,
                 z: SpectralState, fz: SpectralState):
    """One Newton refinement step through the staged per-config executable.

    The host-level indirection exists so :func:`_refined_state` keeps its
    concrete best-state/early-exit control flow (and tests keep a seam to
    fake incomplete steps) while the linearize + GCROT + residual work runs
    as one compiled program.  Arguments are committed to ``cfg.device``
    exactly like the eager Krylov lane's RHS pin.
    """
    # The first step receives eager arrays and later steps this executable's
    # committed outputs; one commitment keeps one compiled step.
    arguments = commit_to_single_device(tuple(
        _pin_concrete(cfg, tree) for tree in (z, fz, params, frozen, dof_mask)))
    z, fz, residual_norm, iterations, linear = _refine_step_core(
        *arguments, cfg)
    _count(cfg, refinement_steps=1,
           refinement_krylov_iterations=int(iterations))
    return z, fz, residual_norm, linear


@functools.partial(jax.jit, static_argnames=("cfg", "chunk"))
def _refine_probe_core(z: SpectralState, params: ImplicitParams,
                       frozen: SpectralState, dof_mask: SpectralState,
                       indices: Array, cfg: ImplicitConfig, chunk: int):
    """Responses of the colored probes ``indices`` of the raw operator at ``z``."""
    return _raw_block_system(params, cfg, frozen, dof_mask, _active_state_fields(cfg), chunk,
                             z_star=z, probe_indices=indices)


@functools.partial(jax.jit, static_argnames=("cfg",))
def _refine_block_factor_core(z: SpectralState, params: ImplicitParams,
                              frozen: SpectralState, dof_mask: SpectralState,
                              cfg: ImplicitConfig, responses: tuple | None = None):
    """Raw block factors, scales and bands linearized at the iterate ``z``.

    The one compiled block factorization of a config: the anchor's Newton
    steps, the Jacobian and the adjoint all consume its output.  ``responses``
    are the probe responses of :func:`_refine_probe_core` run in pieces; without
    them the probes run inside this program.
    """
    fields = _active_state_fields(cfg)
    probe = int(np.ceil(np.sqrt(len(fields) * int(dof_mask.R_cos.shape[1]))))
    if responses is not None:
        responses = jnp.concatenate(responses)[:3 * len(fields) * int(dof_mask.R_cos.shape[1])]
    system = _raw_block_system(params, cfg, frozen, dof_mask, fields, probe, z_star=z,
                               responses=responses)
    return (system.factors, system.row_scale, system.column_scale,
            system.lower, system.diagonal, system.upper)


@functools.partial(jax.jit, static_argnames=("cfg",))
def _refine_block_step_core(z: SpectralState, params: ImplicitParams,
                            frozen: SpectralState, dof_mask: SpectralState,
                            factors, cfg: ImplicitConfig):
    """Block-preconditioned Newton step; returns ``(z, F(z), |F(z)|, its, linear)``.

    Solves the raw residual's linearization at ``z`` with GMRES
    right-preconditioned by ``factors`` (the raw block factorization, possibly
    from an earlier iterate) to the refinement's forcing term, and evaluates
    the preconditioned residual the anchor is certified on at the new iterate.
    Raw and preconditioned residuals share the root.
    """
    raw = residual_fn(cfg, frozen, dof_mask, formulation="raw")
    F = residual_fn(cfg, frozen, dof_mask)
    project = _dof_projector(cfg, dof_mask)
    value, linear = jax.linearize(lambda t: raw(t, params), z)
    b_flat, unravel = ravel_pytree(value)
    block_factors, row_scale, column_scale = factors

    def precondition(w):
        return ravel_pytree(_block_inverse_apply(
            block_factors, lambda tree: _pack_active(cfg, tree),
            lambda matrix: _unpack_active(cfg, matrix), project,
            row_scale, column_scale, unravel(w)))[0]

    restart = min(_REFINE_BLOCK_MAX_ITERATIONS, int(b_flat.shape[0]))
    sol = _solvax_gmres(
        lambda y: ravel_pytree(linear(unravel(y)))[0], -b_flat,
        precond=precondition, restart=restart, rtol=_REFINE_FORCING, atol=0.0,
        max_restarts=1)
    z_new = jax.tree.map(jnp.add, z, unravel(sol.x))
    fz_new = F(z_new, params)
    return (z_new, fz_new, _tree_norm(fz_new), sol.iterations,
            sol.residual_norm / jnp.linalg.norm(b_flat))


def _refine_block_factors(cfg: ImplicitConfig, params: ImplicitParams,
                          frozen: SpectralState, dof_mask: SpectralState,
                          z: SpectralState):
    """Raw block factors at ``z`` through the staged per-config executable."""
    factors = _block_bands(cfg, params, frozen, dof_mask, z)[:3]
    _count(cfg, refinement_factorizations=1)
    return factors


#: Bands are reused at the same parameters while the evolved iterate moved by
#: less than this fraction of its norm.  The anchor's Newton steps and the
#: Jacobian's backsolve use them only as a preconditioner of the exact raw
#: operator, which certifies the result, so a nearby factorization costs
#: at most a few Krylov iterations.  The refinement moves the iterate by
#: 3e-4..2e-3 (QA example) between the two factorizations it would otherwise
#: pay (0.2 s each, 92% in the 3 * block_size colored JVP probes).
_BANDS_REUSE_TOL = 1.0e-2

#: Relative residual the Jacobian's backsolve iterates to on supplied bands.
_STALE_BANDS_RTOL = 1.0e-12


#: Most probe threads chosen automatically; one XLA:CPU program does not scale past a few
#: threads, so concurrent programs are what use the remaining cores.
_MAX_PROBE_WORKERS = 8


def set_probe_workers(cfg: ImplicitConfig, workers: int | None) -> None:
    """Run the colored probes of ``cfg``'s block factorization, and the column chunks of its
    block Jacobian, on ``workers`` threads.

    Each thread runs the same compiled program on its slice, so the result is the
    single-program one.  ``1`` keeps one program; ``None`` takes the CPU count (at most
    :data:`_MAX_PROBE_WORKERS`) on a CPU device and ``1`` on an accelerator.
    """
    if workers is not None and int(workers) < 1:
        raise ValueError("probe_workers must be a positive integer or None")
    _PROBE_WORKERS[cfg] = None if workers is None else int(workers)


def _traced() -> bool:
    """A Python trace or monitoring tool (coverage, a debugger) is active: the probe threads deadlock under one."""
    monitoring = getattr(sys, "monitoring", None)
    tools = (monitoring.COVERAGE_ID, monitoring.DEBUGGER_ID, monitoring.PROFILER_ID) if monitoring else ()
    return sys.gettrace() is not None or any(monitoring.get_tool(tool) for tool in tools)


def probe_workers(cfg: ImplicitConfig) -> int:
    """Threads the probes and Jacobian columns of ``cfg`` are split over (:func:`set_probe_workers`); one while a
    trace function is active."""
    workers = _PROBE_WORKERS.get(cfg)
    if workers is None and _traced():
        return 1
    if workers is None:
        cpu = getattr(cfg.device, "platform", jax.default_backend()) == "cpu"
        workers = min(available_cpus(), _MAX_PROBE_WORKERS) if cpu else 1
    return workers


def _probe_responses(cfg: ImplicitConfig, arguments: tuple) -> tuple | None:
    """Colored probe responses of the factorization at ``arguments`` from worker threads, in
    slices of equal length (``None``: the factorization program runs its own probes)."""
    workers = probe_workers(cfg)
    if workers <= 1:
        return None
    mn = int(arguments[3].R_cos.shape[1])
    block = len(_active_state_fields(cfg)) * mn
    total = 3 * block
    # Together the slices batch as many probes at a time as one program would.
    budget = max(1, min(block, max(8, _COLORED_PROBE_BUDGET // int(cfg.resolution.ns))) // workers)
    batches = -(-(-(-total // workers)) // budget)
    chunk = -(-total // (workers * batches))
    indices = np.minimum(np.arange(workers * batches * chunk), total - 1).reshape(workers, -1)
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        return tuple(pool.map(lambda part: _refine_probe_core(*arguments, part, cfg, chunk), indices))


def _block_bands(cfg: ImplicitConfig, params: ImplicitParams,
                 frozen: SpectralState, dof_mask: SpectralState,
                 z: SpectralState | None = None) -> tuple:
    """:func:`_refine_block_factor_core` output at ``z`` (default ``frozen``).

    A call at ``frozen`` itself (the Jacobian's) returns the previous
    factorization of this config when the parameters are unchanged and
    ``frozen`` is within :data:`_BANDS_REUSE_TOL` of its iterate; the
    refinement's own steps always refactor.
    """
    arguments = commit_to_single_device(tuple(
        _pin_concrete(cfg, tree)
        for tree in (frozen if z is None else z, params, frozen, dof_mask)))
    key = _params_key(params)
    # The iterate as P sees it: a refinement passes P(z) and the Jacobian the
    # raw state, which differ by the frozen m=1 antisymmetric part.  Host
    # arithmetic: an eager jnp op here would add compiled programs.
    parts = {name: np.asarray(getattr(arguments[0], name)) * np.asarray(getattr(dof_mask, name))
             for name in _STATE_FIELDS}
    if cfg.lconm1 and int(cfg.resolution.ntor) > 0:
        pos, neg = _m1_pair_columns(cfg)
        v = parts["Z_sin"]
        v[:, pos] = v[:, neg] = 0.5 * (v[:, pos] + v[:, neg])
        if cfg.resolution.lasym:
            v = parts["Z_cos"]
            v[:, pos], v[:, neg] = 0.5 * (v[:, pos] - v[:, neg]), 0.5 * (v[:, neg] - v[:, pos])
    zp = np.concatenate([np.ravel(parts[name]) for name in _STATE_FIELDS])
    hit = _LAST_BANDS.get(cfg)
    if z is None and hit is not None and hit[0] == key and (
            np.linalg.norm(zp - hit[1]) <= _BANDS_REUSE_TOL * np.linalg.norm(zp)):
        _count(cfg, block_bands_reused=1)
        return hit[2]
    _count(cfg, block_factorizations=1,
           block_bands_rejected=int(z is None and hit is not None))
    bands = _refine_block_factor_core(*arguments, cfg, _probe_responses(cfg, arguments))
    _LAST_BANDS[cfg] = (key, zp, bands)
    return bands


def _refine_block_step(cfg: ImplicitConfig, params: ImplicitParams,
                       frozen: SpectralState, dof_mask: SpectralState,
                       z: SpectralState, factors):
    """One block-preconditioned Newton step (see :func:`_refine_block_step_core`)."""
    arguments = commit_to_single_device(tuple(
        _pin_concrete(cfg, tree) for tree in (z, params, frozen, dof_mask)))
    z, fz, residual_norm, iterations, linear = _refine_block_step_core(
        *arguments, factors, cfg)
    _count(cfg, refinement_steps=1,
           refinement_krylov_iterations=int(iterations))
    return z, fz, residual_norm, linear


def _refined_state(cfg: ImplicitConfig, params: ImplicitParams,
                   state: SpectralState,
                   dof_mask: SpectralState,
                   *, initial_correction: SpectralState | None = None,
                   krylov: bool = True) -> SpectralState:
    """Newton-refine ``state`` onto the root of the frozen residual ``F``.

    The implicit function theorem defines the derivative of the equilibrium
    only AT that root, and the host solver does not stop there: ``ftol``
    gates the sum of squares of the force, leaving ``|F| ~ sqrt(ftol)``, and
    where ``dF/dz`` has a small singular value that residual is a large
    displacement (see :attr:`ImplicitConfig.refine_tol`).  Refining here, in
    the one place every lane reads the state from, keeps the value and the
    gradient anchored at the same point, which is what makes the gradient
    match the frozen-path FD: the FD's own Newton endpoints are roots too, so
    it measures ``dm/dx`` there as well.

    ``P`` confines the correction to the evolved dofs, so the refined state
    solves exactly the equations the host solver iterates, only closer.  Any
    refinement that fails to improve the residual, a stalled Krylov step, a
    non-finite iterate, leaves ``state`` untouched: the anchor is an
    accuracy gain, not a precondition for returning a state; a state left
    above ``refine_tol`` gets NaN tangents and status 3 (:func:`_anchor_certified`).
    A first pass whose block phase ends above ``_REFINE_FAR_STALL * refine_tol``
    stops there, without the Krylov fallback.
    """
    tol = float(cfg.refine_tol)
    if not np.isfinite(tol) or tol <= 0.0:
        return state
    # A first trial passes eager arrays and a later one the previous refined,
    # committed state; one commitment keeps one residual executable.
    state, params, dof_mask = commit_to_single_device((state, params, dof_mask))
    P = _dof_projector(cfg, dof_mask)
    F = residual_fn(cfg, state, dof_mask)
    z0 = P(state)
    fz = F(z0, params)
    base = float(_tree_norm(fz))
    if not np.isfinite(base) or base <= tol:
        return state
    def block_from(z, residual):
        # Newton through one raw block factorization at the start iterate.
        # Past ``tol`` a step continues only while it still gains a decade,
        # so the anchor lands at the residual floor.
        if _REFINE_BLOCK_MAX_STEPS <= 0:
            return z, residual
        factors = _refine_block_factors(cfg, params, state, dof_mask, z)
        best_z, best, stalled = z, residual, 0
        for _ in range(_REFINE_BLOCK_MAX_STEPS):
            z, _, residual_norm, linear = _refine_block_step(
                cfg, params, state, dof_mask, z, factors)
            previous, residual = residual, float(residual_norm)
            if not np.isfinite(residual):
                break
            if residual < best:
                best_z, best = z, residual
            stalled = stalled + 1 if residual > _REFINE_BLOCK_STALL * previous else 0
            if stalled and best <= tol:
                break
            if stalled >= 2 or (float(linear) > _REFINE_MIN_PROGRESS
                                and residual >= previous):
                break
        return best_z, best

    def refine_from(z, fz, residual):
        block_z, block = block_from(z, residual)
        if block <= tol:
            return block_z, block
        if _REFINE_BLOCK_MAX_STEPS > 0 and block > _REFINE_FAR_STALL * tol:
            _ANCHOR_STALLED[id(cfg)] = True
            return z, residual
        if not krylov:
            return (block_z, block) if block < residual else (z, residual)
        # The block finish missed: replay the Krylov refinement from the same
        # start and keep whichever lands lower.
        best_z, best = z, residual
        for _ in range(_REFINE_MAX_STEPS):
            # GCROT avoids the small-eigenvalue stagnation seen with ordinary
            # restarted GMRES on this fixed-point solve; the linearize +
            # solve + residual evaluation run as one staged per-config
            # executable (see _refine_step_core).
            z, fz, residual_norm, linear = _refine_step(
                cfg, params, state, dof_mask, z, fz)
            previous, residual = residual, float(residual_norm)
            if not np.isfinite(residual):
                break
            # Newton need not be monotone: iterate from the latest point but
            # retain the best state seen.
            if residual < best:
                best_z, best = z, residual
            if best <= tol:
                break
            # No Newton direction: see _REFINE_MIN_PROGRESS.
            if float(linear) > _REFINE_MIN_PROGRESS and residual >= previous:
                break
        if block < best:
            return block_z, block
        return best_z, best

    if initial_correction is not None:
        candidate = jax.tree.map(jnp.add, z0, P(initial_correction))
        candidate_f = F(candidate, params)
        candidate_residual = float(_tree_norm(candidate_f))
        if np.isfinite(candidate_residual) and candidate_residual < base:
            # Newton continues from the guess even when it already meets
            # ``tol``: stopping there would leave the state wherever the
            # previous trial's correction put it, so the same parameters
            # would give values that depend on the call history.
            warm_z, warm = refine_from(candidate, candidate_f, candidate_residual)
            if warm <= tol:
                correction = P(jax.tree.map(
                    lambda a, b: a - b, warm_z, z0))
                return jax.tree.map(jnp.add, state, correction)

    # A warm guess that misses the tolerance cannot alter numerical results:
    # replay the original refinement from the host-solver state.
    _ANCHOR_STALLED.pop(id(cfg), None)
    best_z, best = refine_from(z0, fz, base)
    if _ANCHOR_STALLED.get(id(cfg)):
        return state
    # A pass that lowered |F| but missed ``tol`` usually stopped because its
    # first Newton step started outside the quadratic region; restarting from
    # the best iterate refactorizes there and lands inside it.  Restarts are
    # kept only when they certify: an uncertified restart from a far trial
    # point drifts to a different, lower-|F| state that is not the solve's
    # answer, and the next trials warm-start from it.
    restart_z, restart = best_z, best
    for _ in range(_REFINE_RESTARTS):
        if not (tol < restart < base):
            break
        next_z, next_residual = refine_from(
            restart_z, F(restart_z, params), restart)
        if not next_residual < restart:
            break
        restart_z, restart = next_z, next_residual
    _ANCHOR_STALLED.pop(id(cfg), None)  # only the first pass decides
    if restart <= tol:
        best_z, best = restart_z, restart
    if best >= base:
        return state
    correction = P(jax.tree.map(lambda a, b: a - b, best_z, z0))
    return jax.tree.map(jnp.add, state, correction)


# structural-signature -> host dof mask.  The mask depends only on the
# resolution, the symmetry/lconm1 mode families and the ncurr force branch —
# NOT on parameter values or ``ImplicitConfig`` object identity.  It must be
# keyed by structural signature, not identity: ``make_config`` mints a fresh
# ``eq=False`` object per call, so identity keying would recompute the
# mask on every ``im.run``.  Fixed-boundary support is now constructed
# analytically; caching still avoids repeated device allocation and also
# preserves the original cross-config contract.
_MASK_CACHE: dict[tuple, SpectralState] = {}


def _mask_cache_key(cfg: ImplicitConfig) -> tuple:
    """Structural identity of the dof mask (see :func:`_dof_mask`).

    Everything the mask's zero pattern depends on and nothing else, so two
    configs that differ only in parameter values, tolerances, iteration caps,
    the multigrid schedule or object identity share one entry.  ``resolution``
    is a value-hashable frozen dataclass (``mpol/ntor/ntheta/nzeta/nfp/lasym/
    ns``); ``lconm1`` drives the m=1 pair equalization; ``ncurr`` is carried as
    a conservative safety margin for the current-constrained force branch.
    """
    return (cfg.resolution, bool(cfg.lconm1), int(cfg.inp.ncurr))


def _host_solve_and_mask(cfg: ImplicitConfig, params_np, *,
                         refine: bool = True) -> tuple:
    # This function may execute on a pure_callback WORKER THREAD, where the
    # caller's thread-local ``jax.default_device`` context is not active.
    # Re-enter the config's device context explicitly, otherwise everything
    # created here — including the primed ``_template_runtime`` cache entry —
    # commits to JAX's default device and later mixes devices with the
    # explicitly placed state (observed as NaN diagnostics / zero gradients
    # on a non-default GPU).
    with _device_context(cfg):
        return _host_solve_and_mask_impl(cfg, params_np, refine=refine)


def _host_solve_and_mask_impl(cfg: ImplicitConfig, params_np, *,
                              refine: bool | str = True) -> tuple:
    _HOST_ERROR.clear()  # fresh callback: drop any stale relayed error
    # The callback payload arrives committed to the runtime's LOCAL CPU
    # regardless of ``cfg.device``, and ``jnp.asarray`` preserves an existing
    # commitment (``_device_context`` steers only fresh uncommitted arrays);
    # unpinned parameters would mix devices with the cfg.device-committed
    # template inside ``runtime_from_params``.  Explicit per-leaf device_put
    # rehomes them.
    params = _device_pin(cfg, jax.tree.map(jnp.asarray, params_np))

    def host_solve():
        try:
            return _host_solve(cfg, params)
        except VmecError as exc:
            # Relay the typed exception (module docstring, "Zero-crash typed
            # errors through the callback"): stash it and raise a SHORT
            # sentinel — pure_callback would otherwise bury it in a multi-KB
            # traceback dump with the typed class lost.
            _HOST_ERROR.append(exc)
            raise RuntimeError(
                f"host equilibrium solve failed with {type(exc).__name__} "
                "(re-raised typed at the pure_callback call site)") from None

    result = host_solve()
    as_np = lambda t: jax.tree.map(  # noqa: E731
        lambda a: np.asarray(a, dtype=np.float64), t)
    # Prime the per-cfg-identity template *concretely* here (this host
    # callback runs outside any trace): the jitted residual ``F`` later calls
    # ``runtime_from_params`` -> ``_template_runtime(cfg)`` under a jax.jit
    # trace, where the host-side ``run_setup`` cannot run, so the lru_cache
    # must be filled by a concrete call first.  Prime the structural boundary
    # tables for the same reason: letting the first residual trace populate
    # their ordinary Python cache would leak tracers into later calls.
    _template_runtime(cfg)
    _boundary_pack_tables(cfg)
    # Structural dof mask, shared across parameter values and config objects
    # at one resolution — see _MASK_CACHE.  Fixed-boundary support is an exact
    # mode-table invariant, so do not pay for force evaluations and VJPs to
    # rediscover it at first use.
    cache_key = _mask_cache_key(cfg)
    mask = _MASK_CACHE.get(cache_key)
    if mask is None:
        mask = as_np(_fixed_boundary_dof_mask(cfg))
        _MASK_CACHE[cache_key] = mask
    # Anchor the state at the root of the residual the adjoint linearizes, so
    # every consumer — value, cotangent and linearization — reads the same
    # point (see _refined_state).  ``refine=False`` is the problem-factory
    # seed preflight, which only validates shape/finiteness and never
    # differentiates: it skips the (expensive) anchor so the first user
    # output is not held behind it, and the first derivative evaluation —
    # which memo-hits this solve — computes the identical refinement then.
    # ``refine="certified"`` (the optimizer status lane) also skips it for a
    # trial past ``max_fsq_ratio``: that trial is rejected whatever the
    # anchor does, and the anchor was most of its cost.
    rejected = lambda: refine == "certified" and not (  # noqa: E731
        bool(result.converged) or _fsq(result) <= cfg.max_fsq_ratio * cfg.ftol)
    if not refine or rejected():
        return as_np(result.state), mask
    # The forward solve picks its own device (AUTO), so rehome its state
    # beside the parameters before refining: on cfg.device, or where the
    # callback payload is committed when no device is carried.
    home = cfg.device if cfg.device is not None else _params_committed_device(params)
    dof_mask = _device_pin(cfg, jax.tree.map(jnp.asarray, mask))
    state = _refine_fixed_point(
        cfg, params, result.state if home is None else jax.device_put(result.state, home),
        dof_mask)
    key = _params_key(params)
    if _LAST_REFINED[cfg][2] and _SEEDED_SOLVE.get(cfg) == key:
        # A warm seed can land where the anchor cannot reach refine_tol while
        # the cold solve of the same point certifies: re-solve cold and anchor
        # that state (the hot-restart cache then holds it).
        _count(cfg, cold_retries=1)
        for memo in (_LAST_SOLVE, _LAST_REFINED, _HOT_CACHE, _PERTURB_SEED,
                     _LAST_REFINEMENT_CORRECTION):
            memo.pop(cfg, None)
        result = host_solve()
        if rejected():
            return as_np(result.state), mask
        state = _refine_fixed_point(
            cfg, params, result.state if home is None else jax.device_put(result.state, home),
            dof_mask)
    return as_np(state), mask


def _host_solve_and_mask_status(cfg: ImplicitConfig, params_np) -> tuple:
    """Status-returning host callback for optimization trial points.

    Status is 0 for a derivative-certified state, 1 for a failed solve, 2
    when the iteration budget was exhausted above ``cfg.max_fsq_ratio``, and
    3 when the fixed-point anchor ended above ``cfg.refine_tol``.
    The final force residual and its ratio to ``ftol`` accompany the state so
    every optimizer interface applies the same acceptance policy.  That
    residual is the host solver's own, from before the fixed-point refinement
    (which only lowers it), so the acceptance stays conservative.
    """
    with _device_context(cfg):
        _HOST_ERROR.clear()
        error = None
        try:
            state, mask = _host_solve_and_mask_impl(cfg, params_np, refine="certified")
        except VmecError as exc:
            # Direct host calls preserve the typed exception; pure_callback
            # wraps the same error in the relayed sentinel handled below.
            error = exc
        except Exception:
            # Only the short sentinel paired with a relayed typed VmecError is
            # an invalid optimizer trial. Never hide a programming error.
            if not _HOST_ERROR:
                raise
            error = _HOST_ERROR.pop()
        if error is not None:
            _HOST_ERROR.clear()
            _LAST_STATUS_ERROR[cfg] = error
            _LAST_REFINEMENT_CORRECTION.pop(cfg, None)
            params = _device_pin(cfg, jax.tree.map(jnp.asarray, params_np))
            runtime = runtime_from_params(params, cfg)
            state = _initial_state(runtime.setup)
            mask = _MASK_CACHE.get(_mask_cache_key(cfg))
            if mask is None:
                mask = jax.tree.map(jnp.zeros_like, state)
            as_np = lambda tree: jax.tree.map(  # noqa: E731
                lambda value: np.asarray(value, dtype=np.float64), tree
            )
            return as_np(state), as_np(mask), np.int32(1), np.float64(np.inf), np.float64(np.inf)
        _LAST_STATUS_ERROR.pop(cfg, None)
        hit = _LAST_SOLVE.get(cfg)
        params = _device_pin(cfg, jax.tree.map(jnp.asarray, params_np))
        if hit is None or hit[0] != _params_key(params):
            _LAST_STATUS_ERROR[cfg] = RuntimeError(
                "equilibrium solve completed without a certification memo"
            )
            _LAST_REFINEMENT_CORRECTION.pop(cfg, None)
            return (
                state, mask, np.int32(1), np.float64(np.inf), np.float64(np.inf)
            )
        result = hit[1]
        fsq = float(result.fsqr) + float(result.fsqz) + float(result.fsql)
        ratio = fsq / cfg.ftol
        status = 0 if bool(result.converged) or ratio <= cfg.max_fsq_ratio else 2
        refined = _LAST_REFINED.get(cfg)
        if status == 0 and refined is not None and refined[0] == hit[0] and refined[2]:
            status = 3  # anchor above refine_tol: no certified gradient
        if status != 0:
            _LAST_REFINEMENT_CORRECTION.pop(cfg, None)
        return state, mask, np.int32(status), np.float64(fsq), np.float64(ratio)


def _callback_sharding(cfg: ImplicitConfig):
    """Explicit single-device placement of the ``pure_callback`` outputs.

    Without a ``sharding`` the callback results follow the enclosing
    computation's device assignment, NOT ``cfg.device``, on a
    multi-accelerator box a solve traced without an outer context therefore
    materializes the converged state/mask on JAX's default device (two-GPU
    review at the ``_device_pin`` boundary staging: forward leaves correct on
    ``cuda:1`` but the ``wb`` boundary gradient exactly 0.0).  A
    ``SingleDeviceSharding`` on the carried device commits both outputs where
    every other stage of the operation already lives.

    The pin is only expressible WITHIN one platform.  JAX requires the pinned
    device to appear in the enclosing computation's device assignment, and a
    jit compiled for an accelerator does not contain the CPU.  On a GPU box
    :func:`~vmex.core.device.resolve_implicit_device` deliberately stands this
    path down to the CPU, so every ``jax.jit``-wrapped optimization gradient
    pinned cpu:0 inside a cuda:0 computation and died in JAX's lowering with
    ``ValueError: tuple.index(x): x not in tuple`` -- no VMEX frame, no
    actionable message.  Across platforms the callback therefore follows the
    computation, which is JAX's own default; the two-GPU case the paragraph
    above describes keeps its pin, because there both devices are accelerators.
    """
    if cfg.device is None:
        return None
    if getattr(cfg.device, "platform", None) != jax.default_backend():
        return None
    return jax.sharding.SingleDeviceSharding(cfg.device)


def _host_call(cfg: ImplicitConfig, host: Callable, result_shape, *args):
    """Run a host solve: directly on concrete arguments, behind ``pure_callback`` in a trace.

    A direct call leaves no XLA program waiting for the solve.  Behind a
    callback the solve can deadlock: the operations its caller starts
    meanwhile queue behind the callback and can hold every place the CPU
    backend gives to waiting work, and the solve needs one for its own (JAX
    0.10); a GPU computation that waits on the callback blocks its compiles.
    Under ``jax.jit`` the enclosing GPU computation owns the placement, so that
    case raises unless an earlier concrete solve of this config (the
    optimizer's seed) already compiled.
    """
    on_accelerator = getattr(cfg.device, "platform", "cpu") != "cpu"
    # A fresh constant is a tracer inside ``jax.jit`` even when no argument is.
    traced = any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves((args, jnp.zeros(()))))
    if (traced and on_accelerator and jax.default_backend() == cfg.device.platform
            and _LAST_SOLVE.get(cfg) is None):
        raise ValueError(
            "jax.jit over an implicit solve with an explicit GPU device can deadlock when the "
            "host solve compiles; solve once outside jit first, or use device='cpu' or 'auto'.")
    if traced:
        return jax.pure_callback(host, result_shape, *args, sharding=_callback_sharding(cfg))
    cpu = jax.local_devices(backend="cpu")[0]
    with jax.default_device(cpu):  # as JAX runs a callback
        out = host(*jax.device_put(args, cpu))
        if on_accelerator:
            return _device_pin(cfg, jax.tree.map(jnp.asarray, out))
    # Placed as a callback's results are: on ``cfg.device`` or the arguments' device, committed if an argument is.
    # A partitioned argument has no placement that fits the results.
    home = next((leaf.sharding for leaf in jax.tree.leaves(args)
                 if getattr(leaf, "committed", False) and leaf.is_fully_replicated), None)
    sharding = _callback_sharding(cfg)
    if home is not None:
        return jax.device_put(out, sharding or home)
    with contextlib.nullcontext() if sharding is None else jax.default_device(cfg.device):
        return jax.tree.map(jnp.asarray, out)


def _on_host(fn: Callable, cfg: Any, *args):
    """Run a ``pure_callback`` host body in the main thread's trace context.

    JAX runs callback bodies under ``default_device(<first CPU device>)`` and
    the default device is part of the jit trace-cache key, so every lane the
    host solve reached from inside a callback was traced and compiled a second
    time when the same lane had already run on the main thread (the seed solve
    of every optimization). On a CPU backend that device already is the
    default, so clearing the override changes no placement; other backends
    keep JAX's CPU pin.
    """
    cpu = jax.default_backend() == "cpu"
    with jax.default_device(None) if cpu else contextlib.nullcontext():
        return fn(cfg, *args)


@contextlib.contextmanager
def _forward_trace_context():
    """Trace like the forward solve: no abstract mesh set.

    ``custom_vjp`` runs a backward rule under an empty abstract mesh, which is
    part of the jit trace-cache key, so each lane the forward solve had
    already compiled (the free-boundary anchor's bulk blocks and edge
    response) compiled again in the backward pass.  Values are unchanged.
    """
    from jax._src import config as jax_config, mesh as jax_mesh

    # jax 0.10 moved the state from ``config`` to ``mesh`` (and with it
    # ``config_ext``, still in ``config`` on the jax 0.6 that Python 3.10 gets).
    state = getattr(jax_mesh, "abstract_mesh_context_manager", None) or \
        jax_config.abstract_mesh_context_manager
    config_ext = getattr(jax_mesh, "config_ext", None) or jax_config.config_ext
    previous = state.swap_local(config_ext.unset)
    try:
        yield
    finally:
        state.set_local(previous)


@functools.lru_cache(maxsize=2 * _CONFIG_CANON_MAX)
def _host_callable(fn: Callable, cfg: Any) -> Callable:
    """Stable-identity host callback ``fn(cfg, *args)`` for ``pure_callback``.

    ``jax.pure_callback`` keys its staged computation partly on the callback
    callable's identity (``functools.partial`` compares by identity), so a
    per-call partial minted a fresh cache key and recompiled the (small)
    callback program on every ``run``/``solve_implicit``, one measured
    ``jit(pure_callback)`` recompile per warm objective evaluation.  Memoized
    per canonical config identity, bounded like ``_CONFIG_CANON`` so entries
    expire together (eviction costs a recompile, never correctness).
    """
    return functools.partial(_on_host, fn, cfg)


def _callback_solve(params: ImplicitParams, cfg: ImplicitConfig):
    """``pure_callback`` host solve returning ``(state, dof_mask)``.

    Shared by :func:`solve_implicit`, ``_solve_implicit_fwd`` and
    :func:`solve_implicit_with_aux`.  Outputs carry the config's
    single-device sharding (see :func:`_callback_sharding`).  Re-raises the
    ORIGINAL typed :class:`VmecError` deposited in ``_HOST_ERROR`` by
    ``_host_solve_and_mask`` (``from None`` suppresses the noisy
    ``JaxRuntimeError`` context) so eager callers see the short typed
    exception.  Under ``jax.jit`` this try/except is trace-time only and the
    (short, sentinel-carrying) runtime error surfaces at the jit boundary
    instead, see the module docstring.
    """
    try:
        return _host_call(cfg, _host_callable(_host_solve_and_mask, cfg),
                          (_state_struct(cfg), _state_struct(cfg)), params)
    except Exception:
        if _HOST_ERROR:
            raise _HOST_ERROR.pop() from None
        raise


def _callback_solve_status(params: ImplicitParams, cfg: ImplicitConfig):
    """Return state, mask, status, FSQ, and FSQ/ftol without exceptions."""
    status_struct = jax.ShapeDtypeStruct((), jnp.int32)
    scalar_struct = jax.ShapeDtypeStruct((), jnp.float64)
    return _host_call(
        cfg, _host_callable(_host_solve_and_mask_status, cfg),
        (_state_struct(cfg), _state_struct(cfg), status_struct, scalar_struct, scalar_struct),
        params)


def _state_struct(cfg: ImplicitConfig) -> SpectralState:
    mn = int(np.asarray(_static_tables(cfg.resolution)[0].m).size)
    s = jax.ShapeDtypeStruct((cfg.resolution.ns, mn), jnp.float64)
    return SpectralState(*(s,) * 6)


def _traced_tol(cfg: ImplicitConfig, adjoint_tol):
    return jnp.asarray(cfg.adjoint_tol if adjoint_tol is None else adjoint_tol,
                       jnp.float64)


def solve_implicit(params: ImplicitParams, cfg: ImplicitConfig,
                   adjoint_tol=None) -> SpectralState:
    """Differentiable equilibrium solve: ``params -> converged SpectralState``.

    Forward: the fast opaque host solver (``jax.pure_callback``; multigrid /
    adaptive control invisible to AD, only the fixed point defines the
    derivative).  Backward: preconditioned matrix-free adjoint (module
    docstring).  Compose with :func:`runtime_from_params` and the helpers
    (:func:`mhd_energy`, :func:`aspect_ratio`, ...) to build objectives, or
    use :func:`run`.  ``adjoint_tol`` (default ``cfg.adjoint_tol``) is a
    traced argument: changing it never recompiles.
    """
    return _solve_implicit(params, _traced_tol(cfg, adjoint_tol), cfg)


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def _solve_implicit(params, tol, cfg):
    return _callback_solve(params, cfg)[0]


def _solve_implicit_fwd(params, tol, cfg):
    with _device_context(cfg):
        params = _device_pin(cfg, params)
        state, mask = _callback_solve(params, cfg)
        state = _device_pin(cfg, state)
        mask = _device_pin(cfg, mask)
    return state, (params, state, mask, tol)


def solve_implicit_with_aux(params: ImplicitParams, cfg: ImplicitConfig):
    """Return ``(state, dof_mask)`` using the same callback as solve_implicit."""
    return _callback_solve(params, cfg)


def solve_implicit_status(
    params: ImplicitParams, cfg: ImplicitConfig, adjoint_tol=None
) -> tuple[SpectralState, Array, Array, Array]:
    """Differentiable equilibrium with an exception-free trial status.

    Status is 0 for a derivative-certified state, 1 for a failed solve, 2
    for an under-converged state, and 3 when the fixed-point anchor ended
    above ``cfg.refine_tol``.  ``fsq`` and ``fsq_ratio`` expose the force
    residual used for that decision.  Only status 0 has an implicit pullback.
    ``adjoint_tol`` is traced as in :func:`solve_implicit`.
    """
    return _solve_status(params, _traced_tol(cfg, adjoint_tol), cfg)


@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
def _solve_status(params, tol, cfg):
    state, _, status, fsq, fsq_ratio = _callback_solve_status(params, cfg)
    return state, status, fsq, fsq_ratio


def _solve_implicit_status_fwd(params, tol, cfg):
    with _device_context(cfg):
        params = _device_pin(cfg, params)
        state, mask, status, fsq, fsq_ratio = _callback_solve_status(params, cfg)
        state, mask = _device_pin(cfg, (state, mask))
    return (state, status, fsq, fsq_ratio), (params, state, mask, status, tol)


# ---------------------------------------------------------------------------
# Adjoint execution site, device binding, instrumentation, convergence check
# ---------------------------------------------------------------------------
#
# WHERE THE ADJOINT ACTUALLY EXECUTES (hardware-verified): a custom-VJP
# backward runs HOST-EAGERLY on the *caller's* thread with concrete arrays —
# not under a trace and not on the ``pure_callback`` worker thread — unless
# the caller wraps the whole gradient in ``jax.jit`` (the
# ``optimize.minimize`` scalar path does; then every value below is a
# tracer).  Host-eagerly, each fresh constant the Krylov solve creates
# follows the *thread-local* default device, and the ``lax.while_loop`` the
# iteration compiles to follows its committed operands.  The helpers below
# therefore bind the SMALLEST possible computation to ``cfg.device``: the
# raveled RHS is pinned with an explicit ``jax.device_put`` (commits,
# steering the loop) and the solver call runs inside the config's
# ``jax.default_device`` context (steering eager fresh constants) —
# independent of any caller-held context; cheap no-ops when no device is
# carried.
#
# The scalar reverse rule does not build that Krylov loop eagerly:
# ``_solve_implicit_bwd_impl`` calls :func:`_adjoint_gcrot_core`, a
# module-level ``jax.jit`` keyed on the (canonical) static config that takes
# the per-call linearization data — ``(params, z_star, frozen, dof_mask,
# b)`` — as traced arguments.  Closing the loop body over each call's
# linearization residuals instead would miss the ``jit(while)`` compile
# cache on every un-jitted ``jax.grad`` repeat (5.4-6.5 s per warm
# gradient).  Placement of the staged core follows its committed inputs —
# the explicit ``device_put`` pins ``_solve_implicit_bwd`` applies at the
# boundary.  The eager pin+context binding below is the execution
# contract for the lanes that call :func:`_adjoint_solve_gcrot` /
# :func:`_adjoint_solve` directly (fixed-point refinement, multi-RHS rows,
# Jacobian correctors, frozen-path FD, free-boundary traced branch).

#: Environment gate for the off-by-default adjoint instrumentation: set
#: ``VMEX_ADJOINT_DEBUG=1`` to print one ``[vmex adjoint]`` line per stage
#: (devices + commitment + norm) of every reverse pass — enough for a
#: hardware session to localize a device-placement divergence to a stage
#: without rebuilding.  Read per call so tests can toggle it via the
#: environment without reloading the module.
_ADJOINT_DEBUG_ENV = "VMEX_ADJOINT_DEBUG"


def _adjoint_debug_enabled() -> bool:
    value = os.environ.get(_ADJOINT_DEBUG_ENV, "")
    return value.strip().lower() not in ("", "0", "false", "off")


def _debug_stage(stage: str, tree: Any) -> None:
    """One ``[vmex adjoint] <stage>: devices=... committed=... norm=...`` line.

    Concrete leaves report their device set, commitment and joint 2-norm
    (forcing a sync, acceptable under an explicit debug gate); traced leaves
    (gradient under an outer ``jax.jit``/``jax.vmap``) report ``traced``, the
    execution-site information itself.  No-op unless the environment gate is
    set.
    """
    if not _adjoint_debug_enabled():
        return
    devices: set[str] = set()
    committed: set[bool] = set()
    total = 0.0
    traced = False
    for leaf in jax.tree.leaves(tree):
        if isinstance(leaf, jax.core.Tracer):
            traced = True
        elif isinstance(leaf, jax.Array):
            devices.update(str(d) for d in leaf.devices())
            committed.add(bool(getattr(leaf, "committed", False)))
            total += float(jnp.vdot(leaf, leaf).real)
        elif isinstance(leaf, np.ndarray):
            devices.add("host-numpy")
            total += float(np.vdot(leaf, leaf).real)
    where = "traced" if traced else (",".join(sorted(devices)) or "-")
    norm = "traced" if traced else f"{float(np.sqrt(total)):.9e}"
    print(f"[vmex adjoint] {stage}: devices={where} "
          f"committed={sorted(committed)} norm={norm}", file=sys.stderr)


def _pin_concrete(cfg: ImplicitConfig, tree):
    """:func:`_device_pin`, skipping tracer leaves.

    Inside a trace (the vmapped multi-RHS rows, a jitted gradient) placement
    is governed by the transformation and the boundary pins the callers
    already apply; a ``device_put`` on a batch tracer is unnecessary there.
    Concrete leaves (the host-eager reverse pass) are committed to
    ``cfg.device``. Duck-typed configs without a ``device`` attribute mean
    "no device carried".
    """
    device = getattr(cfg, "device", None)
    if device is None:
        return tree
    return jax.tree.map(
        lambda a: jax.device_put(a, device)
        if isinstance(a, (jax.Array, np.ndarray))
        and not isinstance(a, jax.core.Tracer) else a,
        tree,
    )


#: Acceptance slack on the adjoint residual: a GCROT stall within
#: ``slack * adjoint_tol * ||b||`` still yields a gradient-accurate lambda
#: (``make_config`` defaults ``adjoint_tol`` to 1e-11, two orders tighter
#: than the ~1e-9 gradient parity the tests pin; the optimization entry
#: points default to 1e-6), while anything beyond it is rejected, never
#: returned as a plausible gradient.
_ADJOINT_RESIDUAL_SLACK = 10.0


def _adjoint_acceptance(cfg: ImplicitConfig, b_norm, rtol=None):
    """Largest acceptable true residual for an adjoint solve of RHS norm."""
    tol = cfg.adjoint_tol if rtol is None else rtol
    return _ADJOINT_RESIDUAL_SLACK * tol * b_norm


def _finite_verdict(passed, residual_norm, tolerance, solution):
    """``passed`` only when the residual, the tolerance and every entry of ``solution`` are finite.

    The tolerances scale with ``||rhs||`` and, for the block solves, with
    ``|mu|`` (:func:`_residual_roundoff`), so an overflow makes them infinite:
    an infinite residual (``inf <= inf``) or any finite one would otherwise
    pass.  For finite values the verdict is ``passed`` unchanged.
    """
    finite = jnp.isfinite(residual_norm) & jnp.isfinite(tolerance)
    for leaf in jax.tree.leaves(solution):
        finite = finite & jnp.all(jnp.isfinite(leaf))
    return jnp.logical_and(passed, finite)


def _raise_adjoint_unconverged(cfg: ImplicitConfig, *, iterations: int,
                               residual_norm: float, tolerance: float,
                               method: str | None = None):
    method = method or (
        f"GCROT({cfg.adjoint_gcrot_m}, {cfg.adjoint_gcrot_k})"
    )
    raise AdjointSolveError(
        message=(
            f"implicit adjoint {method} solve did not converge: residual "
            f"{residual_norm:.3e} > acceptance {tolerance:.3e} "
            f"(= {_ADJOINT_RESIDUAL_SLACK:g} x adjoint_tol x ||rhs||) after "
            f"{iterations} Krylov iterations "
            f"(max_restarts={cfg.adjoint_maxiter})"),
        hint=("increase adjoint_maxiter / adjoint_gcrot_m / adjoint_gcrot_k "
              "or loosen adjoint_tol; an unconverged adjoint is a silently "
              "wrong gradient and is never returned"),
        iterations=int(iterations),
        residual_norm=float(residual_norm),
        tolerance=float(tolerance),
    )


def _tree_norm(tree):
    return jnp.sqrt(sum(
        (jnp.vdot(v, v).real for v in jax.tree.leaves(tree)),
        jnp.asarray(0.0),
    ))


def _linear_response_report(sol, rhs, cfg: ImplicitConfig, rtol=None):
    b_norm = _tree_norm(rhs)
    tolerance = _adjoint_acceptance(cfg, b_norm, rtol)
    return LinearResponseReport(
        residual_norm=sol.residual_norm,
        tolerance=tolerance,
        iterations=sol.iterations,
        converged=_finite_verdict(
            jnp.logical_or(sol.converged, sol.residual_norm <= tolerance),
            sol.residual_norm, tolerance, sol.x),
    )


def _checked_adjoint_x(sol, b_flat, cfg: ImplicitConfig):
    """Enforce adjoint convergence; never return an unconverged ``lambda``.

    Host-eager reverse passes (the default execution site, see the section
    note) raise the typed :class:`~vmex.core.errors.AdjointSolveError` with
    iteration/residual info.  Under a trace the concrete check is impossible
    - there the returned ``x`` is NaN-poisoned on failure instead, so the
    gradient can never silently pass a finiteness check (the vmapped
    multi-RHS caller re-checks its rows concretely and raises the same typed
    error).
    """
    b_norm = jnp.linalg.norm(b_flat)
    accept = _adjoint_acceptance(cfg, b_norm)
    ok = _finite_verdict(jnp.logical_or(sol.converged, sol.residual_norm <= accept),
                         sol.residual_norm, accept, sol.x)
    if not any(isinstance(v, jax.core.Tracer)
               for v in (ok, sol.x, sol.residual_norm, sol.iterations)):
        if not bool(np.asarray(ok)):
            _raise_adjoint_unconverged(
                cfg, iterations=int(np.asarray(sol.iterations)),
                residual_norm=float(np.asarray(sol.residual_norm)),
                tolerance=float(np.asarray(accept)))
        return sol.x
    return jnp.where(ok, sol.x, jnp.full_like(sol.x, jnp.nan))


def _adjoint_solve(A, b, cfg: ImplicitConfig, *, x0=None, max_restarts=None,
                   rtol=None, precond=None):
    """Adjoint linear solve ``(dF/dz)^T lambda = b`` via ``solvax.gmres``.

    ``solvax.gmres`` operates on flat ``(n,)`` vectors, so the pytree ``b``
    is raveled and the matrix-free operator ``A`` wrapped to match (exactly
    the pytree GMRES: ``ravel_pytree`` is a linear isomorphism).
    ``rtol = adjoint_tol``, ``atol = 0``, Arnoldi cycle size
    ``adjoint_restart``, up to ``adjoint_maxiter`` restarts.

    ``x0`` (pytree like ``b``) warm-starts GMRES, solvax checks the initial
    residual before the first Arnoldi cycle, so a warm start already at
    tolerance costs exactly one matvec (the corrector pass over the
    block-tridiagonal direct solve).  ``max_restarts`` overrides
    ``cfg.adjoint_maxiter`` for such short corrector budgets.  ``precond``
    (pytree to pytree) right-preconditions the iteration.

    Runs bound to ``cfg.device`` (RHS/x0 pinned, solver call inside the
    config's device context), see the adjoint execution-site note above.
    Best-effort by contract (Newton/corrector callers inspect ``sol``
    themselves); convergence is *enforced* only on the reverse-pass default
    :func:`_adjoint_solve_gcrot`.
    """
    b_flat, unravel = ravel_pytree(_pin_concrete(cfg, b))
    b_flat = _pin_concrete(cfg, b_flat)
    x0_flat = None if x0 is None else _pin_concrete(cfg, ravel_pytree(x0)[0])

    def matvec(v):
        return ravel_pytree(A(unravel(v)))[0]

    extra = {} if precond is None else {
        "precond": lambda v: ravel_pytree(precond(unravel(v)))[0]}
    with _device_context(cfg):
        sol = _solvax_gmres(
            matvec, b_flat,
            x0=x0_flat, **extra,
            rtol=(cfg.adjoint_tol if rtol is None else rtol),
            atol=0.0, restart=cfg.adjoint_restart,
            max_restarts=(cfg.adjoint_maxiter if max_restarts is None
                          else int(max_restarts)),
        )
    return unravel(sol.x), sol


def _adjoint_solve_gcrot(A, b, cfg: ImplicitConfig, *, precond=None,
                         rtol=None, max_restarts=None, enforce=True):
    """Adjoint linear solve ``(dF/dz)^T lambda = b`` via ``solvax.gcrot(m, k)``.

    The eager Krylov lane (:func:`implicit_state_pullback_multi_rhs`, the
    fixed-point refinement and the frozen-path FD; the scalar reverse rule
    stages the same solve through :func:`_adjoint_gcrot_core` so warm
    gradient repeats reuse one executable).  Same operator wrapping and
    *exactly the same tolerance* as :func:`_adjoint_solve`. GCROT keeps
    ``k`` recycled deflation directions across its FGMRES cycles, retaining
    the small eigendirections a truncated GMRES restart discards, and
    reaches the identical converged ``lambda`` in fewer matvecs and converges
    at high poloidal mode number (where plain restarted GMRES
    stalls short of ``adjoint_tol`` inside its budget). ``precond`` optionally
    supplies a pytree right preconditioner; ``recycle=None``. ``m``/``k`` are
    capped at the problem size ``n`` so a small system degenerates to an exact
    single-cycle solve.

    Device binding: this call is the adjoint's actual execution site and
    runs HOST-EAGERLY on the caller's thread (section note above), RHS
    pinned to ``cfg.device``, solver call inside the config's device
    context.

    Convergence is ENFORCED: :func:`_checked_adjoint_x` raises the typed
    :class:`~vmex.core.errors.AdjointSolveError` (host-eager) or NaN-poisons
    ``x`` (traced) instead of ever returning an unconverged adjoint as a
    plausible gradient.
    """
    b_flat, unravel = ravel_pytree(_pin_concrete(cfg, b))
    b_flat = _pin_concrete(cfg, b_flat)
    n = int(b_flat.shape[0])
    m = min(int(cfg.adjoint_gcrot_m), n)
    k = min(int(cfg.adjoint_gcrot_k), n)

    def matvec(v):
        return ravel_pytree(A(unravel(v)))[0]

    def precond_flat(v):
        return ravel_pytree(precond(unravel(v)))[0]

    with _device_context(cfg):
        sol = _solvax_gcrot(
            matvec, b_flat,
            precond=None if precond is None else precond_flat,
            rtol=(cfg.adjoint_tol if rtol is None else rtol),
            atol=0.0, m=m, k=k,
            max_restarts=(cfg.adjoint_maxiter if max_restarts is None
                          else int(max_restarts)),
        )
        # Jacobian assembly applies its fallback policy from the returned
        # report. Reverse-mode gradients enforce convergence here.
        x = _checked_adjoint_x(sol, b_flat, cfg) if enforce else sol.x
    return unravel(x), sol


@dataclass(frozen=True)
class _RawBlockSystem:
    """One factored raw-force bulk linearization and exact full operators."""

    factors: Any
    pack: Callable
    unpack: Callable
    project: Callable
    operator: Callable
    operator_t: Callable
    band_operator: Callable
    band_operator_t: Callable
    lower: Array
    diagonal: Array
    upper: Array
    row_scale: Array
    column_scale: Array


def _active_state_fields(cfg: ImplicitConfig) -> tuple[str, ...]:
    if cfg.resolution.lasym:
        return _STATE_FIELDS
    return ("R_cos", "Z_sin", "L_sin")


#: Whole-state workspace vectors the GCROT(m, k) certifier pins per response
#: column beyond its Krylov basis: right-hand side, warm start, iterate,
#: defect, and the raw-operator certification pair, with slack for XLA
#: transients.  The basis itself is counted exactly from the config
#: (``adjoint_gcrot_m + 1`` inner FGMRES vectors plus ``2 k`` recycled
#: ``(C, U)`` directions).
_RESPONSE_WORKSPACE_VECTORS = 8

#: Reverse-tape allowance per probe column, in units of the column's exact
#: ``(3, block_size)`` operand.  The probe VJP retains the three-surface
#: force kernel's real-space intermediates, whose count — unlike their
#: shapes — is an XLA scheduling detail; this fixed allowance converts the
#: shape-exact operand bytes into a conservative tape bound.
_PROBE_TAPE_VECTORS = 64


def _tree_bytes(tree: Any) -> int:
    """Exact byte count of one pytree of arrays, from shapes/dtypes only."""
    return sum(
        int(np.prod(np.shape(leaf), dtype=np.int64))
        * np.dtype(getattr(leaf, "dtype", np.float64)).itemsize
        for leaf in jax.tree.leaves(tree)
    )


def measured_chunk_size(
    dim: int,
    per_column_bytes: int,
    *,
    device: Any = None,
    memory_fraction: float = 0.5,
) -> int:
    """Largest chunk whose per-column workspace fits measured free memory.

    DESC sizes its objective ``jac_chunk_size`` from measured available
    memory divided by a hand-fit per-column constant
    (``desc/objectives/objective_funs.py``, ``desc/__init__.py``); vmex
    knows the response operands' avals exactly, so ``per_column_bytes``
    is computed from the state pytree shapes instead.  Memory model: a
    chunk holds ``chunk`` columns concurrently, each pinning
    ``per_column_bytes`` of workspace, and may claim ``memory_fraction``
    of the measured available bytes, so
    ``chunk = memory_fraction * available // per_column_bytes`` clamped to
    ``[1, dim]`` (:func:`solvax.auto_chunk_size`'s explicit-budget
    regime).  With no measurement available the same helper's square-root
    heuristic bounds the chunk instead.
    """
    return auto_chunk_size(
        int(dim), int(max(1, per_column_bytes)),
        max_memory_bytes=available_memory(device),
        element_bytes=1, memory_fraction=memory_fraction,
    )


def _resolve_chunk_size(
    value: int | str, *, name: str, dim: int, per_column_bytes: int,
    device: Any = None,
) -> int:
    """Turn one user chunk request (positive int or ``"auto"``) into an int."""
    if isinstance(value, str):
        if value != "auto":
            raise ValueError(
                f"{name} must be a positive int or 'auto', got {value!r}")
        return measured_chunk_size(dim, per_column_bytes, device=device)
    if int(value) < 1:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _resolved_chunk_sizes(
    cfg: ImplicitConfig,
    x_star: SpectralState,
    dof_mask: SpectralState,
    active_fields: tuple[str, ...],
    batch: Any,
    probe_chunk_size: int | str,
    response_chunk_size: int | str,
) -> tuple[int, int]:
    """Resolve the probe/response chunk requests for one multi-RHS call.

    Probe columns cost their exact ``(3, block_size)`` local-Jacobian
    operand times the :data:`_PROBE_TAPE_VECTORS` tape allowance; response
    columns cost one whole :class:`SpectralState` (exact bytes from the
    pytree shapes) per live Krylov/workspace vector of the GCROT(m, k)
    certifier.  Budgets come from :func:`measured_chunk_size` against the
    config's resolved placement device.
    """
    itemsize = np.dtype(x_star.R_cos.dtype).itemsize
    block_size = max(1, len(active_fields)) * int(dof_mask.R_cos.shape[1])
    probe = _resolve_chunk_size(
        probe_chunk_size, name="probe_chunk_size", dim=block_size,
        per_column_bytes=3 * block_size * itemsize * _PROBE_TAPE_VECTORS,
        device=cfg.device,
    )
    krylov_vectors = (
        cfg.adjoint_gcrot_m + 1 + 2 * cfg.adjoint_gcrot_k
        + _RESPONSE_WORKSPACE_VECTORS
    )
    response = _resolve_chunk_size(
        response_chunk_size, name="response_chunk_size",
        dim=int(np.shape(jax.tree.leaves(batch)[0])[0]),
        per_column_bytes=_tree_bytes(x_star) * krylov_vectors,
        device=cfg.device,
    )
    return probe, response


# Forward-mode probes vectorized together per surface in the colored band build:
# 4096 // ns probes (132 at ns = 31, 40 at ns = 101) bounds the batch's memory.
_COLORED_PROBE_BUDGET = 4096


def _colored_probes(operator, pack, unpack, project, ns, block_size, dtype, indices, chunk):
    """Responses ``(len(indices), ns, block_size)`` of the colored forward-mode probes ``indices``."""
    surfaces = jnp.arange(ns)

    def probe(index):
        color, q = index // block_size, index % block_size
        mask = (surfaces % 3 == color).astype(dtype)
        delta = mask[:, None] * jax.nn.one_hot(q, block_size, dtype=dtype)[None, :]
        tangent = project(unpack(delta))
        return pack(project(operator(tangent))) + delta - pack(tangent)

    return jax.lax.map(probe, indices, batch_size=int(chunk))


def _colored_bands(operator, pack, unpack, project, ns, block_size, dtype, chunk, responses=None):
    """``(lower, diagonal, upper)`` of a nearest-neighbor block-tridiagonal operator.

    Three-coloring of the radial index: perturbing component ``q`` on every
    surface ``k`` with ``k % 3 == c`` leaves each output row ``i`` excited by
    exactly one of its neighbors ``i - 1, i, i + 1``, so ``3 * block_size``
    forward-mode probes of the full operator recover every block, in place of
    ``ns * block_size`` sequential reverse sweeps of the local kernel.  Inactive
    columns get the identity, as in the per-row build.  ``responses`` are the
    ``3 * block_size`` probe responses when the caller ran the probes itself.
    """
    surfaces = jnp.arange(ns)
    if responses is None:
        responses = _colored_probes(operator, pack, unpack, project, ns, block_size, dtype,
                                    jnp.arange(3 * block_size), chunk)
    responses = responses.reshape(3, block_size, ns, block_size)  # color, input, row, output

    def band(offset):
        # Row ``i`` of the band reads the response of surface ``i + offset`` to
        # the probe of that surface's color.  One joint gather picks exactly
        # those (input, output) blocks; indexing the color first would
        # materialize an ``(ns, block, ns, block)`` intermediate, quadratic in
        # the radial count (30 GB per band at ns = 65, block = 939).
        neighbor = jnp.clip(surfaces + offset, 0, ns - 1)
        columns = responses[neighbor % 3, :, surfaces, :]  # row, input, output
        return jnp.swapaxes(columns, 1, 2)

    lower, diagonal, upper = band(-1), band(0), band(1)
    return lower.at[0].set(0.0), diagonal, upper.at[-1].set(0.0)


def _block_factor(lower, diagonal, upper, cfg):
    """Factor raw block bands using the implicit solve's placement."""
    device = cfg.device if cfg.device is not None else jax.config.jax_default_device
    platform = getattr(device, "platform", device) or jax.default_backend()
    if str(platform) in ("gpu", "cuda", "rocm"):
        return block_cyclic_reduction_factor(lower, diagonal, upper)
    return block_thomas_factor(lower, diagonal, upper, normalized=True)


def _raw_block_system(
    params: ImplicitParams,
    cfg: ImplicitConfig,
    frozen: SpectralState,
    dof_mask: SpectralState,
    active_fields: tuple[str, ...],
    probe_chunk_size: int,
    *,
    residual: Callable | None = None,
    z_star: SpectralState | None = None,
    runtime: SolverRuntime | None = None,
    physical_state: SpectralState | None = None,
    include_edge: bool = False,
    factor: bool = True,
    bands: tuple | None = None,
    responses: Array | None = None,
    probe_indices: Array | None = None,
) -> _RawBlockSystem:
    """Factor an exactly nearest-neighbor raw-force Jacobian once.

    Each block row is differentiated through the three-surface local force
    kernel, so compilation and temporary storage are independent of the full
    radial extent. ``residual`` remains the exact full operator used to
    certify the blocks. The optional runtime/state arguments let free boundary
    freeze only NESTOR's converged edge pressure while retaining its evolved
    edge row. The default remains the fixed-boundary raw residual.
    ``bands`` takes ``(factors, row_scale, column_scale, lower, diagonal,
    upper)`` already built at this point by :func:`_block_bands`, so a graph
    that only consumes the system does not compile its assembly again.
    ``responses`` are the colored probe responses computed outside the graph
    (:func:`_refine_probe_core`); with ``probe_indices`` the call returns just those
    probes' responses, batched ``probe_chunk_size`` at a time.
    """
    if not active_fields:
        raise ValueError("implicit response has no active state fields")
    if int(probe_chunk_size) < 1:
        raise ValueError("probe_chunk_size must be positive")
    ns = int(cfg.resolution.ns)
    mn = int(dof_mask.R_cos.shape[1])
    n_active = len(active_fields)
    block_size = n_active * mn
    project = _dof_projector(cfg, dof_mask)
    z_star = project(frozen) if z_star is None else project(z_star)
    # The default fixed-boundary system is built by colored forward-mode
    # probes of the full operator; callers that freeze part of the physics
    # (free boundary: NESTOR's edge pressure, the edge row) keep the per-row
    # local kernel, which is what defines their blocks.
    # LFORBAL factors depend on global radial mesh indices. Probe the
    # full frozen-vacuum operator too rather than renumbering a local slice.
    colored = (residual is None and runtime is None and physical_state is None
               and not include_edge) or (runtime is not None and runtime.lforbal)
    residual = (residual_fn(cfg, frozen, dof_mask, formulation="raw")
                if residual is None else residual)

    def pack(tree):
        return jnp.concatenate(
            [getattr(tree, name) for name in active_fields], axis=1
        )

    def unpack(matrix):
        parts = dict(zip(
            active_fields, jnp.split(matrix, n_active, axis=1)
        ))
        return SpectralState(**{
            name: parts.get(name, jnp.zeros((ns, mn), matrix.dtype))
            for name in _STATE_FIELDS
        })

    # Linearized once: every probe, matvec and residual check of this system then
    # applies the stored linear map instead of retracing and recomputing F.
    operator = jax.linearize(lambda z: residual(z, params), z_star)[1]

    # Linearized where it is applied: only the transposed solves use it, and building
    # it for every system traced a full extra residual linearization (seconds).
    operator_t = lambda cotangent: jax.vjp(  # noqa: E731
        lambda z: residual(z, params), z_star)[1](cotangent)[0]
    if bands is not None:
        factors, row_scale, column_scale, lower, diagonal, upper = bands
    else:
        dtype = frozen.R_cos.dtype
        rt = runtime_from_params(params, cfg) if runtime is None else runtime
        if physical_state is None:
            physical_state = _assemble(
                z_star, rt, frozen, project, _edge_mask(cfg))
        zeros = jnp.zeros((3, block_size), dtype=dtype)

        def local_unpack(matrix):
            parts = dict(zip(active_fields, jnp.split(matrix, n_active, axis=1)))
            return SpectralState(**{
                name: parts.get(name, jnp.zeros((3, mn), matrix.dtype))
                for name in _STATE_FIELDS
            })

        def local_pack(tree):
            return jnp.concatenate(
                [getattr(tree, name) for name in active_fields], axis=1)

        def row_jacobian(row, *, axis_closure):
            start = jnp.clip(row - 1, 0, ns - 3)
            base = jax.tree.map(
                lambda value: jax.lax.dynamic_slice_in_dim(value, start, 3),
                physical_state,
            )
            local_mask = jax.tree.map(
                lambda value: jax.lax.dynamic_slice_in_dim(value, start, 3),
                dof_mask,
            )
            local_project = _dof_projector(cfg, local_mask)

            def row_residual(delta):
                unpacked = local_unpack(delta)
                tangent = local_project(unpacked)
                trial = jax.tree.map(jnp.add, base, tangent)
                force = _raw_residual_segment(
                    trial, rt, start, axis_closure=axis_closure,
                    include_edge=include_edge,
                )
                # Inactive columns receive an identity equation so every radial
                # block remains nonsingular; projected callers never excite them.
                regularized = jax.tree.map(
                    lambda value, raw, active: value + raw - active,
                    local_project(force), unpacked, tangent,
                )
                return local_pack(regularized)[row - start]

            # This local Jacobian is wide (block_size outputs, three block_size
            # inputs), so reverse mode needs one third as many linear sweeps as
            # forward mode while retaining only a three-surface tape.  Apply the
            # output cotangent basis in bounded chunks: a bare jacrev vmaps all
            # block_size rows and made the QA startup graph retain gigabytes of
            # batched intermediates despite this otherwise-local construction.
            _, pullback = jax.vjp(row_residual, zeros)
            basis = jnp.eye(block_size, dtype=dtype)
            return chunk_map(
                lambda cotangent: pullback(cotangent)[0],
                basis,
                chunk_size=min(int(probe_chunk_size), block_size),
            )

        if probe_indices is not None:
            return _colored_probes(operator, pack, unpack, project, ns, block_size, dtype,
                                   probe_indices, probe_chunk_size)
        if colored:
            lower, diagonal, upper = _colored_bands(
                operator, pack, unpack, project, ns, block_size, dtype,
                # each probe carries a full-operator tangent; bound the batch by ns
                min(block_size, max(8, _COLORED_PROBE_BUDGET // ns)), responses)
        else:
            # Rows 0 and 1 depend on VMEC's lambda-axis closure. All later rows share
            # one ordinary local kernel; lax.map keeps the compile graph bounded in ns.
            axis_rows = jnp.arange(min(2, ns))
            axis_jacobians = jax.lax.map(
                lambda row: row_jacobian(row, axis_closure=True), axis_rows)
            ordinary_rows = jnp.arange(2, ns)
            ordinary_jacobians = jax.lax.map(
                lambda row: row_jacobian(row, axis_closure=False), ordinary_rows)
            jacobians = jnp.concatenate((axis_jacobians, ordinary_jacobians), axis=0)
            rows = jnp.arange(ns); starts = jnp.clip(rows - 1, 0, ns - 3)

            def select(jacobian, local_column):
                return jax.lax.dynamic_index_in_dim(
                    jacobian, local_column, axis=1, keepdims=False)

            diagonal = jax.vmap(select)(jacobians, rows - starts)
            lower = jnp.zeros_like(diagonal).at[1:].set(jax.vmap(select)(
                jacobians[1:], rows[1:] - 1 - starts[1:]))
            upper = jnp.zeros_like(diagonal).at[:-1].set(jax.vmap(select)(
                jacobians[:-1], rows[:-1] + 1 - starts[:-1]))
            lower = lower.at[0].set(jnp.zeros_like(lower[0]))
            upper = upper.at[-1].set(jnp.zeros_like(upper[-1]))
        tiny = jnp.finfo(dtype).tiny
        row_norm = jnp.maximum(
            jnp.max(jnp.abs(diagonal), axis=-1),
            jnp.maximum(jnp.max(jnp.abs(lower), axis=-1),
                        jnp.max(jnp.abs(upper), axis=-1)))
        row_scale = 1.0 / jnp.maximum(row_norm, tiny)
        lower_r = row_scale[:, :, None] * lower
        diagonal_r = row_scale[:, :, None] * diagonal
        upper_r = row_scale[:, :, None] * upper
        column_norm = jnp.max(jnp.abs(diagonal_r), axis=-2)
        column_norm = column_norm.at[:-1].max(
            jnp.max(jnp.abs(lower_r[1:]), axis=-2))
        column_norm = column_norm.at[1:].max(
            jnp.max(jnp.abs(upper_r[:-1]), axis=-2))
        column_scale = 1.0 / jnp.maximum(column_norm, tiny)
        lower_scaled = lower_r * column_scale[jnp.maximum(
            jnp.arange(ns) - 1, 0)][:, None, :]
        diagonal_scaled = diagonal_r * column_scale[:, None, :]
        upper_scaled = upper_r * column_scale[jnp.minimum(
            jnp.arange(ns) + 1, ns - 1)][:, None, :]
        factors = (_block_factor(
            lower_scaled, diagonal_scaled, upper_scaled, cfg)
                   if factor else None)

    def band_operator(tangent):
        response = block_tridiag_matvec(
            lower, diagonal, upper, pack(project(tangent)))
        return project(unpack(response))

    _, band_pullback = jax.vjp(
        band_operator, jax.tree.map(jnp.zeros_like, frozen))
    band_operator_t = lambda cotangent: band_pullback(cotangent)[0]  # noqa: E731
    return _RawBlockSystem(
        factors, pack, unpack, project, operator, operator_t,
        band_operator, band_operator_t, lower, diagonal, upper,
        row_scale, column_scale,
    )


def _raw_block_solve(
    system: _RawBlockSystem,
    rhs_batch: SpectralState,
    cfg: ImplicitConfig,
    *,
    transpose: bool = False,
) -> tuple[SpectralState, LinearResponseReport]:
    """Solve all raw-force right-hand sides with one stored factorization."""
    rhs_batch = jax.vmap(system.project)(rhs_batch)
    packed = jax.vmap(system.pack)(rhs_batch)
    packed = packed * (system.column_scale if transpose
                       else system.row_scale)[None]
    solution = block_thomas_solve(
        system.factors, jnp.moveaxis(packed, 0, -1), transpose=transpose
    )
    solution = solution * (system.row_scale if transpose
                           else system.column_scale)[..., None]
    solution = jax.vmap(
        lambda matrix: system.project(system.unpack(matrix))
    )(jnp.moveaxis(solution, -1, 0))
    operator = system.operator_t if transpose else system.operator
    residual = jax.vmap(
        lambda x, b: jax.tree.map(jnp.subtract, b, operator(x))
    )(solution, rhs_batch)
    residual_norm = jax.vmap(_tree_norm)(residual)
    tolerance = _adjoint_acceptance(
        cfg, jax.vmap(_tree_norm)(rhs_batch)
    )
    return solution, LinearResponseReport(
        residual_norm=residual_norm,
        tolerance=tolerance,
        iterations=jnp.ones(residual_norm.shape, dtype=jnp.int32),
        converged=residual_norm <= tolerance,
    )


def _pack_active(cfg: ImplicitConfig, tree: SpectralState) -> Array:
    """Concatenate the active state fields (a pure function of ``cfg``)."""
    return jnp.concatenate(
        [getattr(tree, name) for name in _active_state_fields(cfg)], axis=1)


def _unpack_active(cfg: ImplicitConfig, matrix: Array) -> SpectralState:
    """Inverse of :func:`_pack_active` with zeros on inactive fields."""
    names = _active_state_fields(cfg)
    ns = int(cfg.resolution.ns)
    mn = matrix.shape[1] // len(names)
    parts = dict(zip(names, jnp.split(matrix, len(names), axis=1)))
    return SpectralState(**{
        name: parts.get(name, jnp.zeros((ns, mn), matrix.dtype))
        for name in _STATE_FIELDS})


def _block_inverse_apply(
    factors: Any,
    pack: Callable,
    unpack: Callable,
    project: Callable,
    row_scale: Array,
    column_scale: Array,
    rhs: SpectralState,
    *,
    transpose: bool = False,
) -> SpectralState:
    """Apply one stored raw block inverse without rebuilding its factors."""
    if factors is None:
        raise ValueError("raw block factors were not requested")
    packed = pack(project(rhs))
    packed = packed * (column_scale if transpose else row_scale)
    solution = block_thomas_solve(
        factors, packed[..., None], transpose=transpose)[..., 0]
    solution = solution * (row_scale if transpose else column_scale)
    return project(unpack(solution))


def _raw_block_apply(
    system: _RawBlockSystem,
    rhs: SpectralState,
    *,
    transpose: bool = False,
) -> SpectralState:
    """Apply one stored raw block inverse without rebuilding its factors."""
    return _block_inverse_apply(
        system.factors, system.pack, system.unpack, system.project,
        system.row_scale, system.column_scale, rhs, transpose=transpose)


def _implicit_evolved_tangent_multi_rhs(
    params: ImplicitParams,
    cfg: ImplicitConfig,
    x_star: SpectralState,
    dof_mask: SpectralState,
    tangent_batch: ImplicitParams,
    *,
    active_fields: tuple[str, ...],
    probe_chunk_size: int,
    response_chunk_size: int,
    certify_rtol: float | None = None,
    certify_maxiter: int | None = None,
    bands: tuple | None = None,
) -> tuple[SpectralState, LinearResponseReport]:
    """State responses ``dz_j = -(dF/dz)^{-1} dF/dp t_j`` of every tangent.

    One raw block factorization backsolves every right-hand side, and a
    warm-started GMRES on the same raw operator, right-preconditioned by
    those factors, certifies each column to ``certify_rtol``.  A column the
    direct solve already lands costs one matvec; one it misses converges in
    a few preconditioned iterations.  The raw operator is the one the columns
    are consumed through, so the certificate needs no second formulation.
    """
    frozen = jax.lax.stop_gradient(x_star)
    system = _raw_block_system(
        params, cfg, frozen, dof_mask, active_fields, probe_chunk_size,
        bands=bands)
    z_star = system.project(x_star)
    raw_residual = residual_fn(cfg, frozen, dof_mask, formulation="raw")

    def raw_rhs(tangent):
        value = jax.jvp(
            lambda prm: raw_residual(z_star, prm), (params,), (tangent,))[1]
        return jax.tree.map(jnp.negative, value)

    # lax.map, not vmap: jaxlib 0.6.2's algebraic simplifier miscompiles the
    # batched parameter JVP (wrong right-hand sides, silently wrong Jacobian).
    rhs_batch = jax.lax.map(raw_rhs, tangent_batch)
    initial, _ = _raw_block_solve(system, rhs_batch, cfg)

    # Supplied bands may be a nearby point's (see _BANDS_REUSE_TOL): their
    # direct solve is then only a preconditioned guess, so iterate to a
    # tighter tolerance than the certificate, a few matvecs.
    solve_rtol = (certify_rtol if bands is None or certify_rtol is None
                  else jnp.minimum(certify_rtol, _STALE_BANDS_RTOL))

    def correct(args):
        rhs, x0 = args
        solution, krylov = _adjoint_solve(
            system.operator, rhs, cfg, x0=x0, rtol=solve_rtol,
            max_restarts=certify_maxiter,
            precond=lambda r: _raw_block_apply(system, r))
        return solution, _linear_response_report(
            krylov, rhs, cfg, rtol=certify_rtol)

    # The caller decides how to handle a missed certificate. Public optimizer
    # lanes never expose such a response as an exact derivative.
    return chunk_map(correct, (rhs_batch, initial),
                     chunk_size=max(1, int(response_chunk_size)))


def implicit_state_tangent_multi_rhs(
    params: ImplicitParams,
    cfg: ImplicitConfig,
    x_star: SpectralState,
    dof_mask: SpectralState,
    tangent_batch: ImplicitParams,
    *,
    probe_chunk_size: int | str = 1,
    response_chunk_size: int | str = 1,
) -> tuple[SpectralState, LinearResponseReport]:
    """State tangents for several parameter directions, factored once.

    The pure-JAX raw-force Jacobian is exactly block tridiagonal in radius.
    One three-color assembly and SOLVAX factorization therefore initializes
    every right-hand side; a warm-started solve then certifies the ordinary
    preconditioned residual against ``10 * cfg.adjoint_tol * ||rhs||``.  The
    two chunk sizes independently bound probe assembly and response solves;
    each is a positive int (default 1, minimum memory, unchanged behavior)
    or opt-in ``"auto"``, which sizes the chunk from measured available
    memory on the config's placement device divided by the per-column
    workspace computed exactly from the operand avals (see
    :func:`measured_chunk_size` for the memory model).  The ordinary
    implicit reverse rule remains the default for :func:`solve_implicit`.
    """
    active_fields = _active_state_fields(cfg)
    probe_chunk_size, response_chunk_size = _resolved_chunk_sizes(
        cfg, x_star, dof_mask, active_fields, tangent_batch,
        probe_chunk_size, response_chunk_size,
    )
    with _device_context(cfg):
        params, x_star, dof_mask, tangent_batch = _device_pin(
            cfg, (params, x_star, dof_mask, tangent_batch)
        )
        dz_batch, report = _implicit_evolved_tangent_multi_rhs(
            params, cfg, x_star, dof_mask, tangent_batch,
            active_fields=active_fields,
            probe_chunk_size=probe_chunk_size,
            response_chunk_size=response_chunk_size,
        )
        frozen = jax.lax.stop_gradient(x_star)
        project = _dof_projector(cfg, dof_mask)
        edge = _edge_mask(cfg)
        z_star = project(x_star)

        def assemble_tangent(dz, tangent):
            return jax.jvp(
                lambda z, prm: _assemble(
                    z, runtime_from_params(prm, cfg),
                    frozen, project, edge,
                ),
                (z_star, params), (project(dz), tangent),
            )[1]

        state_batch = jax.vmap(assemble_tangent)(dz_batch, tangent_batch)
        state_batch = _nan_unless(
            _anchor_certified(cfg, params, x_star, dof_mask), state_batch)
        return _device_pin(cfg, (state_batch, report))


class _AdjointStats(NamedTuple):
    """Concrete convergence certificate of one staged adjoint solve.

    ``converged`` already folds in the residual-slack acceptance (like
    :func:`_linear_response_report`); ``tolerance`` is the acceptance bound
    the residual was measured against, ready for the typed error message.
    """

    residual_norm: Array
    iterations: Array
    converged: Array
    tolerance: Array


def _residual_roundoff(system: _RawBlockSystem, mu: SpectralState):
    """Round-off level of the residual of ``J_raw^T mu``: ``|| |J|^T |mu| || * eps``.

    A residual this small certifies ``mu`` as the exact answer for a raw
    Jacobian perturbed at machine precision, which is all double precision
    can deliver; it is measured from the stored bands, so it costs one
    banded product.
    """
    def transpose(band):
        return jnp.swapaxes(jnp.abs(band), -1, -2)

    lower = jnp.zeros_like(system.upper).at[1:].set(transpose(system.upper[:-1]))
    upper = jnp.zeros_like(system.lower).at[:-1].set(transpose(system.lower[1:]))
    scale = block_tridiag_matvec(
        lower, transpose(system.diagonal), upper, jnp.abs(system.pack(mu)))
    return (_ADJOINT_RESIDUAL_SLACK * jnp.finfo(scale.dtype).eps
            * jnp.linalg.norm(scale))


def _block_adjoint(system: _RawBlockSystem, pullback: Callable,
                   b: SpectralState, cfg: ImplicitConfig, tol):
    """Raw multiplier ``J_raw^-T b`` from the transposed block factors.

    One refinement pass solves again for the residual measured with
    ``pullback``, the independent raw VJP.  Returns ``(mu, residual_norm,
    tolerance)``: the tolerance of :func:`_adjoint_acceptance`, but never
    below the round-off level of the residual (:func:`_residual_roundoff`).
    A residual relative to ``||b||`` cannot reach ``adjoint_tol = 1e-11`` when
    ``b`` is small against ``J^-T b`` (an objective that is stationary at the
    equilibrium, such as ``wb``): the residual stops at round-off and the
    solve used to fall through to a GCROT run that stalls.
    """
    def defect(mu):
        return jax.tree.map(jnp.subtract, b, system.project(pullback(mu)))

    mu = _raw_block_apply(system, b, transpose=True)
    mu = jax.tree.map(jnp.add, mu, _raw_block_apply(system, defect(mu), transpose=True))
    return mu, _tree_norm(defect(mu)), jnp.maximum(
        _adjoint_acceptance(cfg, _tree_norm(b), tol), _residual_roundoff(system, mu))


@functools.partial(jax.jit, static_argnames=("cfg",))
def _adjoint_block_core(params: ImplicitParams, z_star: SpectralState,
                        frozen: SpectralState, dof_mask: SpectralState,
                        b: SpectralState, tol, cfg: ImplicitConfig):
    """Staged exact adjoint ``(dF_raw/dz)^T mu = b``; returns ``(mu, stats)``.

    The implicit residual is ``F = M F_raw`` with ``M`` the 1-D preconditioner,
    so at the root ``lambda^T dF/dp = mu^T dF_raw/dp`` for ``mu = M^T lambda``:
    the gradient needs only the raw multiplier.  The raw Jacobian is exactly
    block tridiagonal in radius, so one transposed Thomas solve refined once
    reaches round-off, where GCROT on the preconditioned transpose stalls (the
    QI objective of the benchmark seed deck: 16,161 Krylov iterations and a
    gradient 1.1e-3 away from this one).  The probe width is the square root
    of the block size, independent of free memory, so the executable is reused.
    ``mu`` is NaN-poisoned when it misses the adjoint acceptance, as in
    :func:`_adjoint_gcrot_core`.
    """
    fields = _active_state_fields(cfg)
    probe = int(np.ceil(np.sqrt(len(fields) * int(dof_mask.R_cos.shape[1]))))
    system = _raw_block_system(params, cfg, frozen, dof_mask, fields, probe)
    raw = residual_fn(cfg, frozen, dof_mask, formulation="raw")
    _, pullback = jax.vjp(lambda z: raw(z, params), z_star)
    mu, residual_norm, tolerance = _block_adjoint(
        system, lambda value: pullback(value)[0], b, cfg, tol)
    ok = _finite_verdict(residual_norm <= tolerance, residual_norm, tolerance, mu)
    mu = jax.tree.map(lambda value: jnp.where(ok, value, jnp.nan), mu)
    return mu, _AdjointStats(residual_norm=residual_norm,
                             iterations=jnp.zeros((), jnp.int32),
                             converged=ok, tolerance=tolerance)


# The reverse-pass adjoint solve as ONE reusable executable per config.
# Module scope with ``cfg`` static and the per-call linearization data as
# traced arguments is what makes it reusable (exactly the residual-lane
# argument, see ``_preconditioned_residual_lane``): the previous host-eager
# path re-linearized ``F`` per call and handed ``solvax.gcrot`` a fresh
# closure over that call's residuals, so the ``lax.while_loop`` it stages
# missed the compile cache on every un-jitted ``jax.grad`` repeat — the
# measured 5.4-6.5 s ``jit(while)`` recompile dominating the F11 warm
# gradient stage, for symmetric and LASYM decks alike.
@functools.partial(jax.jit, static_argnames=("cfg",))
def _adjoint_gcrot_core(params: ImplicitParams, z_star: SpectralState,
                        frozen: SpectralState, dof_mask: SpectralState,
                        b: SpectralState, tol, cfg: ImplicitConfig):
    """Staged ``(dF/dz)^T lambda = b`` GCROT solve; returns ``(lam, stats)``.

    The host fallback of :func:`_solve_implicit_bwd_impl` when the exact block
    adjoint (:func:`_adjoint_block_core`) misses its certificate.
    Linearizes the preconditioned residual at ``(z_star, params)`` and runs
    the same GCROT(m, k) solve as :func:`_adjoint_solve_gcrot` under one
    ``jax.jit``.  Convergence enforcement is split across the staging
    boundary: the returned ``lam`` is NaN-poisoned when the solve missed the
    acceptance (the trace-time policy of :func:`_checked_adjoint_x`, so a
    traced caller can never silently pass a finiteness check), while the
    host-eager caller re-applies the typed-error policy on the CONCRETE
    ``stats`` via :func:`_enforce_adjoint_stats`.  Placement follows the
    committed arguments, the ``_device_pin`` at the ``_solve_implicit_bwd``
    boundary, matching the eager lane's explicit RHS pin (execution-site
    note above).
    """
    F = residual_fn(cfg, frozen, dof_mask)
    _, vjp_z = jax.vjp(lambda z: F(z, params), z_star)
    b_flat, unravel = ravel_pytree(b)
    n = int(b_flat.shape[0])
    m = min(int(cfg.adjoint_gcrot_m), n)
    k = min(int(cfg.adjoint_gcrot_k), n)

    def matvec(v):
        return ravel_pytree(vjp_z(unravel(v))[0])[0]

    sol = _solvax_gcrot(
        matvec, b_flat, rtol=tol, atol=0.0, m=m, k=k,
        max_restarts=cfg.adjoint_maxiter,
    )
    tolerance = _adjoint_acceptance(cfg, jnp.linalg.norm(b_flat), tol)
    ok = _finite_verdict(jnp.logical_or(sol.converged, sol.residual_norm <= tolerance),
                         sol.residual_norm, tolerance, sol.x)
    x = jnp.where(ok, sol.x, jnp.full_like(sol.x, jnp.nan))
    return unravel(x), _AdjointStats(
        residual_norm=sol.residual_norm, iterations=sol.iterations,
        converged=ok, tolerance=tolerance,
    )


def _enforce_adjoint_stats(cfg: ImplicitConfig, stats: _AdjointStats) -> None:
    """Typed-error half of the :func:`_adjoint_gcrot_core` convergence policy.

    Host-eager (concrete stats, the default execution site) an unaccepted
    solve raises :class:`~vmex.core.errors.AdjointSolveError` with the
    iteration/residual evidence, exactly as :func:`_checked_adjoint_x` does
    on the eager lane.  Under a trace the concrete check is impossible; the
    core has already NaN-poisoned the returned ``lam`` there, so this is a
    no-op and the gradient can never silently pass a finiteness check.
    """
    if any(isinstance(value, jax.core.Tracer) for value in stats):
        return
    if not bool(np.asarray(stats.converged)):
        _raise_adjoint_unconverged(
            cfg, iterations=int(np.asarray(stats.iterations)),
            residual_norm=float(np.asarray(stats.residual_norm)),
            tolerance=float(np.asarray(stats.tolerance)))


def _solve_implicit_bwd(cfg, res, gbar):
    # The backward pass typically executes AFTER the caller's forward context
    # has exited (jax.grad pulls cotangents back later); re-enter the
    # config's device context so eagerly created constants stay colocated —
    # and, decisively, PIN the residuals and the incoming cotangent with
    # explicit device_put, which binds into the staged computation where a
    # context cannot (see _device_pin).
    with _device_context(cfg), _timed(cfg, "adjoint"):
        res = _device_pin(cfg, res)
        gbar = _device_pin(cfg, gbar)
        if cfg.device is None:  # no carried device: one placement, the parameters'
            res, gbar = _on_params_device(res, gbar)
        tol = res[3] if len(res) > 3 else jnp.asarray(cfg.adjoint_tol)
        return _device_pin(cfg, _solve_implicit_bwd_impl(
            cfg, res[:3], gbar, tol=tol)) + (jnp.zeros_like(tol),)


def _on_params_device(res, gbar):
    """``(res, gbar)`` on the parameters' device when their concrete leaves span several.

    The adjoint's Krylov fallback otherwise mixes them silently: a cotangent on
    another device than the parameters gave a gradient error of 3.7e14 against
    a norm of 16.5 on a GPU host, while the block path stayed right.
    """
    leaves = [a for a in jax.tree.leaves((res, gbar))
              if isinstance(a, jax.Array) and not isinstance(a, jax.core.Tracer)]
    devices = {d for a in leaves for d in a.devices()}
    home = [a for a in jax.tree.leaves(res[0])
            if isinstance(a, jax.Array) and not isinstance(a, jax.core.Tracer)]
    if len(devices) < 2 or not home:
        return res, gbar
    return jax.device_put((res, gbar), next(iter(home[0].devices())))


def _solve_implicit_bwd_impl(cfg, res, gbar, tol=None):
    params, x_star, dof_mask = res
    certified = _anchor_certified(cfg, params, x_star, dof_mask)
    if certified is not None and not isinstance(certified, jax.core.Tracer) \
            and not bool(certified):
        return (jax.tree.map(lambda a: jnp.full_like(a, jnp.nan), params),)
    tol = cfg.adjoint_tol if tol is None else tol
    frozen = jax.lax.stop_gradient(x_star)
    edge_mask = _edge_mask(cfg)
    P = _dof_projector(cfg, dof_mask)
    F = residual_fn(cfg, frozen, dof_mask, formulation="raw")

    z_star = P(x_star)

    debug = _adjoint_debug_enabled()
    if debug:
        import threading
        print(f"[vmex adjoint] backward entry: thread="
              f"{threading.current_thread().name} default_device="
              f"{jax.config.jax_default_device} cfg.device={cfg.device}",
              file=sys.stderr)

    # (dF_raw/dz)^T mu = P gbar through the block factors, staged once per
    # config (_adjoint_block_core: the linearization and factorization happen
    # INSIDE the jitted core so its residuals are traced arguments, not
    # per-call closure constants).
    b = P(gbar)
    if debug:
        _debug_stage("adjoint rhs P(gbar)", b)
        # One extra eager operator application, only under the debug gate:
        # places the whole matvec chain (jitted-residual transpose included).
        _, dbg_vjp_z = jax.vjp(lambda z: F(z, params), z_star)
        _debug_stage("operator application (dF/dz)^T b", dbg_vjp_z(b)[0])
    lam, stats = _adjoint_block_core(params, z_star, frozen, dof_mask, b, tol, cfg)
    staged = any(isinstance(value, jax.core.Tracer) for value in stats)
    if not staged and not bool(np.asarray(stats.converged)):
        # A missed block certificate (a far-from-root anchor or a singular
        # factor) falls back to the preconditioned Krylov adjoint.
        lam, stats = _adjoint_gcrot_core(params, z_star, frozen, dof_mask, b, tol, cfg)
        F = residual_fn(cfg, frozen, dof_mask)
    _enforce_adjoint_stats(cfg, stats)
    if staged:
        # A compiled adjoint: how often it runs is not observable on the host.
        _mark_compiled_adjoint(cfg)
    else:
        _count(cfg, adjoints=1,
               adjoint_krylov_iterations=int(np.asarray(stats.iterations)))
    if debug:
        _debug_stage("recovered lambda", lam)

    # -lambda^T dF/dp ...
    _, vjp_p = jax.vjp(lambda prm: F(z_star, prm), params)
    g1 = vjp_p(jax.tree.map(jnp.negative, lam))[0]
    if debug:
        _debug_stage("implicit parameter contribution -lambda^T dF/dp", g1)
    # ... plus the direct boundary(p) path through the fixed edge row.
    _, vjp_p2 = jax.vjp(
        lambda prm: _assemble(z_star, runtime_from_params(prm, cfg),
                              frozen, P, edge_mask), params)
    g2 = vjp_p2(gbar)[0]
    if debug:
        _debug_stage("direct parameter contribution", g2)
    return (_nan_unless(certified, jax.tree.map(jnp.add, g1, g2)),)


_solve_implicit.defvjp(_solve_implicit_fwd, _solve_implicit_bwd)


def _solve_implicit_status_bwd(cfg, res, gbar):
    """Use the ordinary adjoint on success and a zero pullback on failure."""
    params, state, mask, status, tol = res
    state_bar, _, _, _ = gbar  # diagnostics have no differentiable cotangent
    zeros = jax.tree.map(jnp.zeros_like, params)

    def success(args):
        prm, solved, dof_mask, cotangent = args
        return _solve_implicit_bwd_impl(
            cfg, (prm, solved, dof_mask), cotangent, tol=tol
        )[0]

    operands = (params, state, mask, state_bar)
    if not isinstance(status, jax.core.Tracer):
        # An un-jitted gradient runs this rule host-eagerly with a concrete
        # status. A lax.cond here would be traced and compiled again on every
        # call (the success branch captures per-call linearization data as
        # constants); the free-boundary rule branches the same way.
        gradient = success(operands) if int(status) == 0 else zeros
    else:
        gradient = jax.lax.cond(status == 0, success, lambda _: zeros, operands)
    return (_device_pin(cfg, gradient), jnp.zeros_like(tol))


_solve_status.defvjp(
    _solve_implicit_status_fwd, _solve_implicit_status_bwd
)


def implicit_state_pullback_multi_rhs(
    params: ImplicitParams,
    cfg: ImplicitConfig,
    x_star: SpectralState,
    dof_mask: SpectralState,
    gbar_batch: SpectralState,
    *,
    solver: str = "gcrot",
    probe_chunk_size: int | str = 1,
    response_chunk_size: int | str = 1,
) -> ImplicitParams:
    """Batched state-cotangent pullback with shared implicit-linearization setup.

    This preserves the scalar solve_implicit VJP and only adds a helper for
    callers that already have several state cotangents for the same fixed
    point.  ``solver="gcrot"`` (default) solves every row with preconditioned
    Krylov.  ``solver="block"`` factors the raw nearest-neighbor radial
    Jacobian once and solves every row exactly with the transposed factors,
    refined once and certified like the scalar rule.  Runs inside the config's
    device context (see ``_solve_implicit_bwd``); the two chunk sizes bound
    probe assembly and right-hand-side solves independently, each a
    positive int (default 1, unchanged behavior) or opt-in ``"auto"``,
    sized from measured available memory and the exact per-column operand
    bytes (see :func:`measured_chunk_size`).
    """
    if solver not in ("gcrot", "block"):
        raise ValueError("solver must be 'gcrot' or 'block'")
    active_fields = (
        _active_state_fields(cfg) if solver == "block" else ()
    )
    probe_chunk_size, response_chunk_size = _resolved_chunk_sizes(
        cfg, x_star, dof_mask, active_fields, gbar_batch,
        probe_chunk_size, response_chunk_size,
    )
    with _device_context(cfg):
        params = _device_pin(cfg, params)
        x_star = _device_pin(cfg, x_star)
        dof_mask = _device_pin(cfg, dof_mask)
        gbar_batch = _device_pin(cfg, gbar_batch)
        return _device_pin(cfg, _nan_unless(
            _anchor_certified(cfg, params, x_star, dof_mask),
            _implicit_state_pullback_multi_rhs_impl(
                params, cfg, x_star, dof_mask, gbar_batch,
                solver=solver, active_fields=active_fields,
                probe_chunk_size=probe_chunk_size,
                response_chunk_size=response_chunk_size)))


def _neopax_raw_block_solve(
    params, cfg, x_star, dof_mask, rhs, *, probe_chunk_size=1, transpose=False,
):
    """Legacy NEOPAX raw block inverse, without equilibration or refinement."""
    frozen = jax.lax.stop_gradient(x_star)
    project = _dof_projector(cfg, dof_mask)
    z_star = project(x_star)
    residual = residual_fn(cfg, frozen, dof_mask, formulation="raw")
    ns = int(cfg.resolution.ns)
    mask = jax.device_get(dof_mask)
    mn = int(np.asarray(mask.R_cos).shape[1])
    fields = tuple(name for name in _STATE_FIELDS if np.asarray(getattr(mask, name)).any())
    if not fields:
        return jax.tree.map(jnp.zeros_like, rhs)
    count, width = len(fields), len(fields) * mn

    def pack(tree):
        return jnp.concatenate([jnp.asarray(getattr(tree, name), jnp.float64) for name in fields], axis=1)

    def unpack(matrix):
        parts = dict(zip(fields, jnp.split(matrix, count, axis=1)))
        return SpectralState(**{
            name: parts.get(name, jnp.zeros((ns, mn), matrix.dtype)) for name in _STATE_FIELDS
        })

    def probe(spec):
        color, field, column = spec
        matrix = jnp.where(
            (jnp.arange(ns) % 3 == color)[:, None],
            jax.nn.one_hot(column, mn, dtype=jnp.float64)[None], 0.,
        )
        stack = jax.nn.one_hot(field, count, dtype=jnp.float64)[:, None, None] * matrix[None]
        direction = unpack(jnp.concatenate([stack[i] for i in range(count)], axis=1))
        response = jax.jvp(lambda z: residual(z, params), (z_star,), (direction,))[1]
        return pack(jax.tree.map(lambda a, b, p: a + (b-p), response, direction, project(direction)))

    probes = chunk_map(probe, (
        jnp.asarray(np.repeat(np.arange(3), width)),
        jnp.asarray(np.tile(np.repeat(np.arange(count), mn), 3)),
        jnp.asarray(np.tile(np.tile(np.arange(mn), count), 3)),
    ), chunk_size=max(1, int(probe_chunk_size))).reshape((3, width, ns, width))
    rows = jnp.arange(ns)

    def band(offset):
        return jnp.swapaxes(probes[(rows+offset) % 3, :, rows, :], 1, 2)

    lower, diagonal, upper = band(-1), band(0), band(1)
    if transpose:
        zeros = jnp.zeros_like(diagonal)
        lower, diagonal, upper = (
            jnp.concatenate([zeros[:1], jnp.swapaxes(upper[:-1], -1, -2)], axis=0),
            jnp.swapaxes(diagonal, -1, -2),
            jnp.concatenate([jnp.swapaxes(lower[1:], -1, -2), zeros[:1]], axis=0),
        )
    factors = block_thomas_factor(lower, diagonal, upper)
    return project(unpack(block_thomas_solve(factors, pack(project(rhs))[..., None])[..., 0]))


def implicit_state_tangent_raw_block(
    params: ImplicitParams,
    cfg: ImplicitConfig,
    x_star: SpectralState,
    dof_mask: SpectralState,
    param_tangent: ImplicitParams,
    *,
    probe_chunk_size: int = 1,
) -> SpectralState:
    """NEOPAX's original frozen raw-block tangent; no response refinement."""
    frozen = jax.lax.stop_gradient(x_star)
    project = _dof_projector(cfg, dof_mask)
    edge = _edge_mask(cfg)
    residual = residual_fn(cfg, frozen, dof_mask, formulation="raw")
    z_star = project(x_star)
    rhs = jax.tree.map(jnp.negative, jax.jvp(
        lambda prm: residual(z_star, prm), (params,), (param_tangent,),
    )[1])
    dz = _neopax_raw_block_solve(
        params, cfg, x_star, dof_mask, rhs, probe_chunk_size=probe_chunk_size,
    )
    return jax.jvp(
        lambda z, prm: _assemble(z, runtime_from_params(prm, cfg), frozen, project, edge),
        (z_star, params), (dz, param_tangent),
    )[1]


def implicit_state_pullback_multi_rhs_raw_block_transpose(
    params: ImplicitParams,
    cfg: ImplicitConfig,
    x_star: SpectralState,
    dof_mask: SpectralState,
    gbar_batch: SpectralState,
    *,
    probe_chunk_size: int = 1,
) -> ImplicitParams:
    """NEOPAX's original paired raw-block transpose and boundary pullback."""
    frozen = jax.lax.stop_gradient(x_star)
    project = _dof_projector(cfg, dof_mask)
    edge = _edge_mask(cfg)
    residual = residual_fn(cfg, frozen, dof_mask, formulation="raw")
    z_star = project(x_star)
    _, assemble_z = jax.vjp(
        lambda z: _assemble(z, runtime_from_params(params, cfg), frozen, project, edge), z_star,
    )
    _, residual_p = jax.vjp(lambda prm: residual(z_star, prm), params)
    _, assemble_p = jax.vjp(
        lambda prm: _assemble(z_star, runtime_from_params(prm, cfg), frozen, project, edge), params,
    )
    rhs = jax.vmap(lambda bar: assemble_z(bar)[0])(gbar_batch)
    multipliers = jax.vmap(lambda value: _neopax_raw_block_solve(
        params, cfg, x_star, dof_mask, value,
        probe_chunk_size=probe_chunk_size, transpose=True,
    ))(rhs)
    implicit_bar = jax.vmap(lambda mu: residual_p(jax.tree.map(jnp.negative, mu))[0])(multipliers)
    boundary_bar = jax.vmap(lambda bar: assemble_p(bar)[0])(gbar_batch)
    return jax.tree.map(jnp.add, implicit_bar, boundary_bar)


def _block_state_pullback(
    params: ImplicitParams,
    cfg: ImplicitConfig,
    x_star: SpectralState,
    dof_mask: SpectralState,
    *,
    active_fields: tuple[str, ...],
    probe_chunk_size: int,
    tol=None,
) -> Callable[[SpectralState], tuple[ImplicitParams, LinearResponseReport]]:
    """One raw block factorization shared by every state-cotangent row.

    Returns ``pullback(gbar) -> (parameter cotangent, report)`` for one row:
    the exact block adjoint refined once (:func:`_block_adjoint`), NaN where
    its certificate misses, then ``-mu^T dF_raw/dp`` plus the direct boundary
    term, as in the scalar rule.  The linearization and factors are built
    here, before the caller maps rows: XLA does not hoist a factorization out
    of a mapped pullback, so mapping the scalar rule over rows pays one
    factorization per chunk.
    """
    frozen = jax.lax.stop_gradient(x_star)
    edge_mask = _edge_mask(cfg)
    P = _dof_projector(cfg, dof_mask)
    F = residual_fn(cfg, frozen, dof_mask, formulation="raw")
    z_star = P(x_star)
    system = _raw_block_system(
        params, cfg, frozen, dof_mask, active_fields, probe_chunk_size
    )
    if isinstance(system.diagonal, jax.core.Tracer):
        _mark_compiled_adjoint(cfg)
    _, vjp_z = jax.vjp(lambda z: F(z, params), z_star)
    _, vjp_p = jax.vjp(lambda prm: F(z_star, prm), params)
    _, vjp_p2 = jax.vjp(
        lambda prm: _assemble(z_star, runtime_from_params(prm, cfg),
                              frozen, P, edge_mask), params)

    def pullback(gbar):
        mu, residual_norm, tolerance = _block_adjoint(
            system, lambda value: vjp_z(value)[0], P(gbar), cfg,
            cfg.adjoint_tol if tol is None else tol)
        converged = _finite_verdict(residual_norm <= tolerance, residual_norm, tolerance, mu)
        mu = jax.tree.map(
            lambda value: jnp.where(converged, value, jnp.nan), mu)
        gradient = jax.tree.map(
            jnp.add, vjp_p(jax.tree.map(jnp.negative, mu))[0],
            vjp_p2(gbar)[0])
        return gradient, LinearResponseReport(
            residual_norm=residual_norm, tolerance=tolerance,
            iterations=jnp.zeros((), jnp.int32), converged=converged)

    return pullback


def _raise_unconverged_rows(cfg: ImplicitConfig, report: LinearResponseReport,
                            method: str | None) -> None:
    """Raise the worst missed row host-eagerly; traced rows stay NaN."""
    if isinstance(report.converged, jax.core.Tracer):
        return
    bad = ~np.asarray(report.converged)
    if np.any(bad):
        residual = np.asarray(report.residual_norm)
        worst = int(np.argmax(np.where(bad, residual, -1.0)))
        _raise_adjoint_unconverged(
            cfg, iterations=int(np.asarray(report.iterations)[worst]),
            residual_norm=float(residual[worst]),
            tolerance=float(np.asarray(report.tolerance)[worst]),
            method=method)


def _implicit_state_pullback_multi_rhs_impl(
    params, cfg, x_star, dof_mask, gbar_batch,
    *, solver="gcrot", active_fields=(), probe_chunk_size=1,
    response_chunk_size=1,
) -> ImplicitParams:
    if solver == "block":
        pullback = _block_state_pullback(
            params, cfg, x_star, dof_mask, active_fields=active_fields,
            probe_chunk_size=probe_chunk_size)
        # Rows cross the map as flat vectors: chunk_map cannot reshape the
        # zero-size state families of a stellarator-symmetric state.
        _, unravel_state = ravel_pytree(x_star)
        _, unravel_params = ravel_pytree(params)

        def flat_row(flat_gbar):
            gradient, report = pullback(unravel_state(flat_gbar))
            return ravel_pytree(gradient)[0], report

        flat_gradients, report = chunk_map(
            flat_row, jax.vmap(lambda gbar: ravel_pytree(gbar)[0])(gbar_batch),
            chunk_size=max(1, int(response_chunk_size)),
        )
        _raise_unconverged_rows(cfg, report, "block-tridiagonal adjoint")
        return jax.vmap(unravel_params)(flat_gradients)

    frozen = jax.lax.stop_gradient(x_star)
    edge_mask = _edge_mask(cfg)
    P = _dof_projector(cfg, dof_mask)
    F = residual_fn(cfg, frozen, dof_mask)
    z_star = P(x_star)

    _, vjp_z = jax.vjp(lambda z: F(z, params), z_star)
    _, vjp_p = jax.vjp(lambda prm: F(z_star, prm), params)
    _, vjp_p2 = jax.vjp(
        lambda prm: _assemble(z_star, runtime_from_params(prm, cfg),
                              frozen, P, edge_mask), params)

    def solve_row(rhs):
        lam, sol = _adjoint_solve_gcrot(
            lambda v: vjp_z(v)[0], rhs, cfg
        )
        return lam, _linear_response_report(sol, rhs, cfg)

    lam_batch, report = jax.vmap(solve_row)(jax.vmap(P)(gbar_batch))
    # A vmapped Krylov row is traced and therefore NaN-poisoned on failure.
    _raise_unconverged_rows(cfg, report, None)
    conv_batch = report.converged
    lam_batch = jax.tree.map(
        lambda value: jnp.where(
            conv_batch.reshape((conv_batch.shape[0],)
                               + (1,) * (value.ndim - 1)),
            value, jnp.full_like(value, jnp.nan),
        ),
        lam_batch,
    )
    g1_batch = jax.vmap(lambda lam: vjp_p(jax.tree.map(jnp.negative, lam))[0])(lam_batch)
    g2_batch = jax.vmap(lambda gbar: vjp_p2(gbar)[0])(gbar_batch)
    return jax.tree.map(jnp.add, g1_batch, g2_batch)


# ---------------------------------------------------------------------------
# Differentiable derived quantities (objective building blocks)
# ---------------------------------------------------------------------------


# The shared geometry->fields->energies pipeline (statephysics.py), jitted
# here for the same reason as the implicit residual (see ``residual_fn``):
# the derived-quantity objectives (:func:`mhd_energy`, :func:`aspect_ratio`,
# ...) all route through it, so compiling it once as a reusable
# sub-computation cuts the enclosing ``jax.grad``/``jacrev`` compile working
# set (R16/R17.2 memory profiling).
_field_chain = jax.jit(_field_chain_shared)


def mhd_energy(state: SpectralState, rt: SolverRuntime) -> tuple[Array, Array]:
    """``(wb, wp)`` in the wout normalization (``bcovar.f``), differentiable."""
    _, _, _, _, energies = _field_chain(state, rt)
    return energies.wb, energies.wp


def plasma_volume(state: SpectralState, rt: SolverRuntime) -> Array:
    """Plasma volume ``volume_p`` [m^3] (``= (2 pi)^2 * hs * sum vp``).

    Quadrature note: this differential-volume sum is pinned by
    :class:`ImplicitSolution.volume` and the FD-cached gradient tables of
    ``tests/test_implicit_grad.py``. Keep it as is.  The canonical
    wout-parity boundary quadrature of the same scalar is
    :func:`vmex.core.statephysics.volume` (re-exported as
    ``optimize.volume``); the two agree to quadrature resolution.
    """
    _, _, _, _, energies = _field_chain(state, rt)
    return (2.0 * jnp.pi) ** 2 * jnp.abs(energies.volume)


def _edge_physical(state: SpectralState, rt: SolverRuntime):
    R_cos, R_sin, Z_cos, Z_sin = _physical_coefficients(
        state, modes=rt.modes, lthreed=rt.setup.lthreed,
        lasym=rt.setup.lasym, lconm1=rt.setup.lconm1,
    )
    scale = jnp.asarray(1.0 / physical_to_internal_scale(rt.modes, rt.trig))
    return (R_cos[-1] * scale, R_sin[-1] * scale,
            Z_cos[-1] * scale, Z_sin[-1] * scale)


def aspect_ratio(state: SpectralState, rt: SolverRuntime,
                 *, ntheta: int = 128, nzeta: int = 32) -> Array:
    """VMEC-convention aspect ratio ``Rmajor_p / Aminor_p`` (differentiable).

    ``Aminor_p = sqrt(<cross-section area>_zeta / pi)`` with the area from
    the shoelace integral ``-oint Z dR/dtheta dtheta`` on the boundary, and
    ``Rmajor_p = volume_p / (2 pi^2 Aminor_p^2)`` (``aspectratio.f``).

    Quadrature note: this shoelace-on-a-fresh-grid variant is pinned by
    :class:`ImplicitSolution.aspect` and the FD-cached solovev gradient
    table of ``tests/test_implicit_grad.py``. Keep it as is.  The canonical
    wout-parity ``aspectratio.f`` boundary quadrature (internal-grid
    ``wint`` weights, equal to the wout ``aspect`` scalar) is
    :func:`vmex.core.statephysics.aspect_ratio` (re-exported as
    ``optimize.aspect_ratio``); the two agree to quadrature resolution.
    """
    rmnc, rmns, zmnc, zmns = _edge_physical(state, rt)
    m = jnp.asarray(np.asarray(rt.modes.m, dtype=float))
    n = jnp.asarray(np.asarray(rt.modes.n, dtype=float) * rt.resolution.nfp)
    theta = jnp.linspace(0.0, 2.0 * jnp.pi, ntheta, endpoint=False)
    zeta = jnp.linspace(0.0, 2.0 * jnp.pi / rt.resolution.nfp, nzeta,
                        endpoint=False)
    ang = (m[:, None, None] * theta[None, :, None]
           - n[:, None, None] * zeta[None, None, :])
    cos, sin = jnp.cos(ang), jnp.sin(ang)
    Z = jnp.einsum("k,ktz->tz", zmns, sin) + jnp.einsum("k,ktz->tz", zmnc, cos)
    dRdt = (-jnp.einsum("k,ktz->tz", m * rmnc, sin)
            + jnp.einsum("k,ktz->tz", m * rmns, cos))
    area = jnp.abs(jnp.mean(jnp.sum(-Z * dRdt, axis=0) * (2.0 * jnp.pi / ntheta)))
    aminor = jnp.sqrt(area / jnp.pi)
    vol = plasma_volume(state, rt)
    rmajor = vol / (2.0 * jnp.pi ** 2 * aminor ** 2)
    return rmajor / aminor


def iota_profile(state: SpectralState, rt: SolverRuntime) -> Array:
    """Full-mesh ``iotaf`` (``add_fluxes.f90``), differentiable.

    ``ncurr = 0``: the prescribed profile in solver poloidal orientation
    (p-dependent through ``ai``);
    ``ncurr = 1``: reconstructed from the converged current-constrained
    ``chips`` exactly as in the solver's result assembly.
    """
    setup = rt.setup
    if int(setup.ncurr) != 1:
        prescribed = jnp.asarray(setup.iotaf)
        return jnp.where(setup.lflip, -prescribed, prescribed)
    _, _, _, fields, _ = _field_chain(state, rt)
    chips = fields.chips
    phips = jnp.asarray(setup.phips)
    safe = jnp.where(phips != 0.0, phips, 1.0)
    iotas = jnp.where(phips != 0.0, chips / safe, 0.0)
    iotaf = 0.5 * (iotas + jnp.roll(iotas, -1))
    iotaf = iotaf.at[0].set(1.5 * iotas[1] - 0.5 * iotas[2])
    iotaf = iotaf.at[-1].set(1.5 * iotas[-1] - 0.5 * iotas[-2])
    return iotaf


def iota_axis(state: SpectralState, rt: SolverRuntime) -> Array:
    """On-axis rotational transform ``iotaf[0]`` of :func:`iota_profile` (differentiable)."""
    return iota_profile(state, rt)[0]


def iota_edge(state: SpectralState, rt: SolverRuntime) -> Array:
    """Boundary rotational transform ``iotaf[-1]`` (differentiable).

    Naming note: the same physical scalar as
    :func:`vmex.core.statephysics.edge_iota` (``optimize.edge_iota``).
    Both agree for ``ncurr = 1``. At ``ncurr = 0``, this evaluates the
    prescribed full-mesh ``iotaf`` endpoint while the wout-parity version
    extrapolates the half-mesh ``iotas``.  ``edge_iota`` is provided as an
    alias here so either spelling works in either module.
    """
    return iota_profile(state, rt)[-1]


edge_iota = iota_edge   # naming-flip alias (see the iota_edge docstring)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImplicitSolution:
    """Differentiable outputs of :func:`run` (a JAX pytree).

    ``runtime`` is the :class:`~vmex.core.solver.SolverRuntime` that
    :func:`run` built internally (``runtime_from_params(params, cfg)``), so
    objective callers can evaluate further ``(state, runtime)`` scalar
    targets without rebuilding it per evaluation.  It is deliberately **not**
    part of the pytree (registered as a dropped field): the solution's
    established pytree structure (six state leaves plus seven scalars) is
    unchanged, and a solution that round-trips through
    ``flatten``/``unflatten`` (e.g. across a ``jax.jit`` boundary) comes back
    with ``runtime = None``.  Inside a ``jax.grad``/``jax.value_and_grad``
    trace of :func:`run` the attribute is available and fully traced, so
    gradients flow through ``runtime``-consuming objectives exactly as
    through an explicit ``runtime_from_params`` rebuild.
    """

    state: SpectralState
    wb: Array
    wp: Array
    wmhd: Array
    volume: Array
    aspect: Array
    iota_axis: Array
    iota_edge: Array
    runtime: SolverRuntime | None = None


_register(ImplicitSolution, drop=("runtime",))


def run(
    source: VmecInput | str,
    params: ImplicitParams | None = None,
    *,
    ns: int | None = None,
    ftol: float | None = None,
    max_iterations: int | None = None,
    mode: str = "cli",
    multigrid: bool = False,
    lconm1: bool = True,
    adjoint_tol: float = 1e-11,
    adjoint_restart: int = 30,
    adjoint_maxiter: int = 300,
    adjoint_gcrot_m: int = 100,
    adjoint_gcrot_k: int = 20,
    refine_tol: float = 1.0e-10,
    device: Any = None,
) -> ImplicitSolution:
    """Differentiable fixed-boundary equilibrium: input -> outputs pytree.

    ``params`` defaults to :func:`params_from_input`; pass a perturbed /
    traced :class:`ImplicitParams` to differentiate, and pass the SAME
    ``device`` to both calls (under ``jax.grad`` the parameters are tracers,
    which carry no placement to infer)::

        inp = VmecInput.from_file("input.solovev")
        gpu = jax.devices("gpu")[1]
        with device_scope(gpu):
            p0 = params_from_input(inp)
            grad = jax.grad(lambda p: run(inp, p).wb)(p0)

    ``wmhd`` follows the printed ``WMHD`` normalization; ``gamma = 1`` inputs
    get ``wmhd = nan`` (as in VMEC).  All outputs are differentiable in
    ``params`` (state via the implicit adjoint; scalars through
    their explicit parameter dependence).

    ``device`` accepts ``"cpu"``, ``"gpu"`` or a ``jax.Device``; omitted
    ``device`` and ``None`` leave placement to JAX.  Use
    :func:`device_scope` around parameter creation and differentiation for a
    non-default accelerator.
    ``"auto"``: when
    ``params`` is supplied with CONCRETE arrays all committed to one
    device, that placement is preserved and used for the whole operation;
    otherwise (no params, tracers under ``jax.grad``, or mixed placement)
    the default CPU preference of this launch-bound path applies, pass
    ``device=`` explicitly when differentiating on an accelerator.  An
    explicit hardware device moves a supplied parameter pytree
    consistently.

    The returned solution also carries the internally built
    :class:`~vmex.core.solver.SolverRuntime` as ``sol.runtime`` (a
    non-pytree convenience attribute, see :class:`ImplicitSolution`), so
    objective code can evaluate additional ``(state, runtime)`` targets such as ``optimize.mean_iota(sol.state, sol.runtime)``, without repeating
    ``runtime_from_params(params, make_config(...))`` per evaluation.
    """
    inp = VmecInput.from_file(source) if isinstance(source, str) else source
    if inp.lfreeb:
        from .errors import VmecInputError
        raise VmecInputError("LFREEB = T: implicit.run needs a fixed-boundary input", hint=(
            "implicit.run differentiates a fixed-boundary equilibrium but the input has "
            "LFREEB = T; use vmex.core.freeboundary_implicit for free-boundary derivatives, or "
            "pass dataclasses.replace(inp, lfreeb=False) to differentiate this boundary as fixed"))
    # Resolve the requested device ONCE and run the entire operation inside
    # its context: the solve and runtime_from_params rebuild static tables
    # from host constants, which otherwise commit to JAX's default device
    # and mix devices (NaNs) with explicitly placed params.  The resolved
    # device is ALSO carried in cfg.device so the pure_callback host thread,
    # the cached runtime template, and the custom-VJP backward — which all
    # execute outside this ``with`` block's thread/lifetime — re-enter the
    # same context on their own.
    cfg = make_config(
        inp, ns=ns, ftol=ftol, max_iterations=max_iterations, mode=mode,
        multigrid=multigrid, lconm1=lconm1, adjoint_tol=adjoint_tol,
        adjoint_restart=adjoint_restart, adjoint_maxiter=adjoint_maxiter,
        adjoint_gcrot_m=adjoint_gcrot_m, adjoint_gcrot_k=adjoint_gcrot_k,
        refine_tol=refine_tol,
    )
    dev = None
    inferred_home = False
    if device is AUTO and params is not None:
        # "auto" preserves a concretely committed parameter pytree's home.
        dev = _params_committed_device(params)
        inferred_home = dev is not None
    if dev is None:
        dev = resolve_implicit_device(device, cfg.resolution)
    # Carrying an accelerator through cfg inserts explicit device_put
    # constraints into every custom-VJP boundary.  On 3-D equilibria that
    # over-constrains the staged graph (and can deadlock); ordinary JAX
    # ownership is both sufficient and reliable on the active/default
    # accelerator.  CPU remains explicitly carried for the measured AUTO
    # optimization policy and for host-device test rigs.
    cfg_device = dev
    if dev is not None and dev.platform != "cpu":
        active = jax.config.jax_default_device
        active = active if active is not None else jax.local_devices()[0]
        if dev != active:
            raise ValueError(
                f"{dev} is not JAX's active/default device; wrap parameter "
                "creation and differentiation in device_scope(device), then "
                "omit device (or pass device=None) to run"
            )
        cfg_device = None
    # replace() mints a fresh instance; re-canonicalize so identity-keyed
    # caches (residual lane, _LAST_SOLVE, template runtime) keep hitting.
    cfg = _canonical_config(dataclasses.replace(
        cfg, device=cfg_device, forward_device=_requested_cpu(device)))
    placement = jax.default_device(dev) if dev is not None else contextlib.nullcontext()
    with placement:
        if params is None:
            params = params_from_input(inp, device=device)
        elif dev is not None and not inferred_home:
            # already home when the device was inferred from the params
            params = jax.tree.map(lambda a: jax.device_put(a, dev), params)
        state = solve_implicit(params, cfg)
        rt = runtime_from_params(params, cfg)
        # ``runtime`` is a dropped, convenience-only output. A cached concrete
        # template may have been primed on another device; rehome that public
        # value without constraining the traced residual/adjoint graph.
        runtime_dev = dev or _params_committed_device(params)
        if runtime_dev is not None and runtime_dev.platform != "cpu":
            rt = _put_numeric_leaves(rt, runtime_dev)
        wb, wp = mhd_energy(state, rt)
        vol = plasma_volume(state, rt)
        gamma = float(rt.gamma)
        wmhd = (wb + wp / (gamma - 1.0)) * (2.0 * np.pi) ** 2
        return ImplicitSolution(
            state=state, wb=wb, wp=wp, wmhd=wmhd, volume=vol,
            aspect=aspect_ratio(state, rt),
            iota_axis=iota_axis(state, rt), iota_edge=iota_edge(state, rt),
            runtime=rt,
        )


# ---------------------------------------------------------------------------
# Gradient diagnostics
# ---------------------------------------------------------------------------


def frozen_path_directional_fd(
    params: ImplicitParams,
    cfg: ImplicitConfig,
    metric_fn: Callable[[SpectralState, SolverRuntime], Array],
    tangent: ImplicitParams,
    *,
    h: float = 1e-4,
    newton_steps: int = 20,
    newton_rtol: float = 1e-11,
) -> tuple[float, dict]:
    """Central FD of ``metric_fn`` along ``tangent`` on the *frozen* solve path.

    The correct finite-difference reference for **solver-sensitive** metrics --
    ``iota`` (derived from the current-constrained ``chips`` at ``ncurr=1``),
    the mirror ratio, the magnetic well, the Boozer/QI residual -- whose value
    reads the converged solver state directly rather than through a smooth bulk
    integral (``wb``, ``aspect``, for which a naive re-solve FD is already
    exact and :func:`jax.grad` matches it to ``rtol <= 1e-6``).

    The implicit adjoint linearizes the fixed point of the **frozen** residual
    ``F`` (preconditioner / mask / branch captured once at ``params``; see the
    module docstring).  This helper captures ``F`` once at ``params`` and
    Newton-solves ``F(z, params +/- h*tangent) = 0`` from the converged ``z*``
    before central-differencing ``metric_fn``, so it equals :func:`jax.grad` of
    the metric contracted with ``tangent`` to solver accuracy, independent of
    where each re-solve's ``ftol`` crossing lands.  A naive re-solve once
    sign-flipped ``d(iota_edge)/d(RBC(-1,1))`` on ``li383_low_res`` (+0.045
    against -0.773) because the released m=1 family moved with the path;
    implicit solves now hold that family (module docstring).

    The Newton steps go through the recycling GCROT solve rather than plain
    restarted GMRES: from a warm start already at the root the step's RHS
    lies along the smallest eigendirection, where a truncated GMRES cycle
    stagnates.  Measured on ``basic_non_stellsym_simsopt``, that stall froze
    the ``-h`` branch at ``|F| = 2.2e-08``, 4e-04 from the root along a
    singular direction of ``dF/dz``, and moved this FD by 35%.

    Returns ``(fd, info)`` where ``info['newton_res']`` are the two frozen-solve
    residual norms; confirm they are small (an unconverged frozen solve
    invalidates the comparison. That stall is exactly what they catch).
    """
    x_star, dof_mask = solve_implicit_with_aux(params, cfg)
    frozen = jax.lax.stop_gradient(x_star)
    P = _dof_projector(cfg, dof_mask)
    edge_mask = _edge_mask(cfg)
    F = residual_fn(cfg, frozen, dof_mask)
    z_star = P(x_star)

    def _norm(t: SpectralState) -> float:
        return float(jnp.sqrt(sum(jnp.vdot(v, v).real for v in jax.tree.leaves(t))))

    def _eval(sign: float) -> tuple[float, float]:
        p_h = jax.tree.map(lambda a, d: a + sign * h * d, params, tangent)
        z = z_star
        r0 = max(_norm(F(z, p_h)), 1.0)
        for step in range(newton_steps):
            fz = F(z, p_h)
            # At least one step: for a small ``h`` the perturbed residual is
            # already below the absolute floor, and stopping there would
            # difference the unmoved state.
            if step and _norm(fz) <= newton_rtol * r0:
                break
            # Newton step (dF/dz) delta = F(z, p_h), matrix-free forward solve.
            _, jvp = jax.linearize(lambda zz: F(zz, p_h), z)
            delta, _ = _adjoint_solve_gcrot(jvp, fz, cfg, enforce=False)
            z = jax.tree.map(lambda a, b: a - b, z, delta)
        rt = runtime_from_params(p_h, cfg)
        x = _assemble(z, rt, frozen, P, edge_mask)
        return float(metric_fn(x, rt)), _norm(F(z, p_h))

    val_p, res_p = _eval(+1.0)
    val_m, res_m = _eval(-1.0)
    return (val_p - val_m) / (2.0 * h), {"newton_res": (res_p, res_m), "h": h}
