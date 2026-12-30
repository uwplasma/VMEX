"""Free-boundary solve: NESTOR vacuum coupling around the core solver.

Implements the ``funct3d.f`` free-boundary block (VMEC2000) on top of the
fixed-boundary iteration of :mod:`vmex.core.solver`:

- **Activation**: ``ivac`` starts at -1 and increments on every iteration
  with ``iter2 > 1`` and ``fsqr + fsqz <= 1e-3``; the first vacuum call
  promotes ``ivac`` 0 -> 1 (``vacuum.f``), prints the ``In VACUUM`` block,
  and triggers the soft-start restart (``restart_iter`` with ``irst = 2``:
  state <- best stored state, zero velocity, ``iter1 = iter2``, ``ijacob += 1``); ``eqsolve.f`` then prints the
  ``VACUUM PRESSURE TURNED ON`` banner and sets ``ivac = 2``.
- **Cadence**: ``ivacskip = mod(iter2 - iter1, nvacskip)`` (forced 0 while
  ``ivac <= 2``); on full steps (``ivacskip == 0``) the Green-function
  kernel/matrix is rebuilt and ``nvacskip = max(nvskip0,
  1/max(0.1, 1e11*(fsqr+fsqz)))``; on skip steps only the analytic source is
  refreshed against the cached matrix (``scalpot.f``).
- **Edge force**: ``bsqvac + presf(ns)`` enters the R/Z edge force rows via
  the :class:`~vmex.core.solver.SolverRuntime` free-boundary seam
  (``lfreeb/bsqvac_edge/presf_ns_scale``, see ``solver._evaluate``), the
  edge row is evolved (``jmax = ns``) and the ``rcon0/zcon0`` constraint
  baselines are damped by 0.9 per active iteration (``funct3d.f``).

The iteration itself runs the *same* traced body as the fixed-boundary
lanes.  Scheduling: the pre-activation fixed-boundary
iterations run as one jitted ``lax.while_loop`` (:func:`_step_lane`)
and the whole post-turn-on steady state, vacuum cadence, constraint damping,
``bsqvac_edge`` refresh and the eqsolve iteration, as another
(:func:`_make_vacuum_lane`); only the single turn-on pass is host-stepped,
because it applies the one-time soft restart and prints the banners.  The
per-iteration numerics are identical to the per-pass host driver.

The one unusual turn-on pass preserves VMEC2000's ordering: its forces use
the geometry computed before the soft restart while the momentum update
evolves the restored best state.  Subsequent passes use the ordinary shared
iteration body.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import functools
import threading
import warnings

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from . import profiles as _profiles
from .aot import AotLane, aot_lane, compile_lane
from .device import AUTO, _placement_device, commit_to_single_device, _put_numeric_leaves, device_context
from .errors import (
    AXIS_REGUESS_FLAG,
    JAC75_FLAG,
    MORE_ITER_FLAG,
    NORM_TERM_FLAG,
    PHIEDGE_ERROR_FLAG,
    SUCCESSFUL_TERM_FLAG,
    VmecConvergenceError,
    VmecError,
    VmecInputError,
    WERROR_MESSAGES,
    notice_compile_fallback,
)
from .fields import magnetic_fields, metric_elements
from .fourier import ModeTable
from .geometry import apply_lambda_axis_closure, apply_lambda_cos_axis_closure, half_mesh_jacobian, real_space_geometry
from .input import VmecInput
from .mgrid import MgridField
from .position_control import (
    ControlledField, PositionControl, PositionControlResult, initial_control,
    measure_position, resolve_position_control, update_control, wrap_field,
)
from .preconditioner_2d import Prec2DConfig
from .printing import (
    emit_flushed,
    FORCE_ITERATIONS_BANNER, compile_notice, improved_axis_block,
    screen_header, screen_line,
    stage_banner,
    vacuum_banner,
)
from .setup import _torflux_functions
from .solver import (
    SolveResult, SolverRuntime, SpectralState, VacuumOutput,
    _LANE_EXECUTABLES, _USED_LANE_KEYS,
    _due_rows_pending,
    _finalize, _geometry, _initial_carry, _physical_coefficients, _select, _initial_state, _leaf_signature,
    _loop_driver_config, _make_body,
    _result_from_carry, _trajectory_rows, _zero_cache, prepare_runtime, resolution_from_input, warn_first_stage_only,
    reguess_initial_axis, runtime_with_baselines,
    _resolve_use_fft,
)
from .transforms import register_pytree_dataclass as _register
from .vacuum import (
    VacuumBasis, VacuumBoundary, VacuumSkipCache, make_vacuum_solver, vacuum_basis,
    vacuum_channels,
)

__all__ = [
    "FreeBoundaryState",
    "VacuumOutput",
    "boundary_from_coefficients",
    "relax_free_boundary_constraint",
    "solve_free_boundary",
]

Array = Any
MU0 = 4.0e-7 * np.pi

#: funct3d.f vacuum activation threshold on fsqr + fsqz.
ACTIVATION_FSQ = 1.0e-3


def _resume_for_vacuum(carry, ivac: int):
    """Prevent a converged fixed-boundary hot start from skipping NESTOR."""
    if ivac != -1 or not bool(carry.done) or int(carry.ier) != SUCCESSFUL_TERM_FLAG:
        return carry
    return replace(
        carry, done=jnp.asarray(False),
        ier=jnp.asarray(NORM_TERM_FLAG, dtype=carry.ier.dtype),
        iteration=carry.iteration + jnp.asarray(1, dtype=carry.iteration.dtype),
    )


# ---------------------------------------------------------------------------
# Per-iteration plasma scalars (bcovar.f tails consumed by vacuum)
# ---------------------------------------------------------------------------


@jax.jit
def _vacuum_scalars(state: SpectralState, rt: SolverRuntime):
    """``(ctor, rbtor, axis_r, axis_z, bsq_edge_extrap, pres_edge)``.

    - ``ctor = signgs*2*pi*(1.5*buco(ns) - 0.5*buco(ns-1))`` with
      ``buco = <B_u>`` (``bcovar.f``/``calc_fbal``);
    - ``rbtor = 1.5*bvco(ns) - 0.5*bvco(ns-1)``;
    - ``axis_r/axis_z``: ``r1/z1(js=1, theta=0, :)``, the ``raxis_nestor``
      arrays of ``funct3d.f``;
    - ``bsq_edge_extrap = 1.5*bsq(ns) - 0.5*bsq(ns-1)`` on the angular grid
      (``bsqsav(:,3)`` for the DEL-BSQ diagnostic).
    """
    setup = rt.setup
    lo = max(setup.s_full.shape[0] - 3, 0)  # only the last two half-mesh rows and the axis row are read
    coeffs = _physical_coefficients(
        state, modes=rt.modes, lthreed=setup.lthreed, lasym=setup.lasym, lconm1=setup.lconm1
    )
    lambda_sin = apply_lambda_axis_closure(state.L_sin, modes=rt.modes, ntor=rt.resolution.ntor)
    lambda_cos = apply_lambda_cos_axis_closure(state.L_cos, modes=rt.modes)

    def synth(a, b, closure):
        R_cos, R_sin, Z_cos, Z_sin = (c[a:b] for c in coeffs)
        return real_space_geometry(
            R_cos=R_cos, R_sin=R_sin, Z_cos=Z_cos, Z_sin=Z_sin,
            lambda_cos=lambda_cos[a:b], lambda_sin=lambda_sin[a:b],
            modes=rt.modes, trig=rt.trig, s=setup.s_full[a:b], axis_closure=closure,
            odd_m_scaling=setup.scalxc[a:b],
        )

    s = setup.s_full[lo:]
    geometry = synth(lo, None, lo == 0)
    axis = synth(0, 1, False)  # even-m axis values need no closure
    jacobian = half_mesh_jacobian(geometry, s=s)
    metrics = metric_elements(geometry, s=s)
    fields = magnetic_fields(
        geometry=geometry, jacobian=jacobian, metrics=metrics, trig=rt.trig,
        s=s, phips=setup.phips[lo:], phipf=setup.phipf[lo:], chips=setup.chips[lo:],
        signgs=setup.signgs, gamma=rt.gamma, mass=setup.mass[lo:],
        lamscale=setup.lamscale, ncurr=setup.ncurr, enclosed_current=setup.icurv[lo:],
    )
    wint = jnp.asarray(rt.weights)  # (ntheta_eff,), zeta-constant wint
    buco = jnp.sum(fields.bsubu * wint[None, :, None], axis=(1, 2))
    bvco = jnp.sum(fields.bsubv * wint[None, :, None], axis=(1, 2))
    sgn = jnp.asarray(float(setup.signgs))
    ctor = sgn * (2.0 * jnp.pi) * (1.5 * buco[-1] - 0.5 * buco[-2])
    rbtor = 1.5 * bvco[-1] - 0.5 * bvco[-2]
    axis_r = axis.R_even[0, 0, :]
    axis_z = axis.Z_even[0, 0, :]
    bsq = fields.total_pressure
    bsq_edge_extrap = 1.5 * bsq[-1] - 0.5 * bsq[-2]
    return ctor, rbtor, axis_r, axis_z, bsq_edge_extrap, fields.pressure[-1]


@functools.partial(jax.jit, static_argnames=("use_fft",))
def _jacobian_ok(state: SpectralState, rt: SolverRuntime,
                 *, use_fft: bool = False) -> Array:
    """funct3d.f Jacobian gate: True while the state's ``tau`` has one sign.

    ``funct3d.f`` calls ``jacobian`` immediately after synthesis and, when
    the sign changed (``irst = 2``, ``iequi = 0``), sets ``gc = 0`` and
    jumps past ``bcovar``, the whole ``IVAC0`` block and the force build;
    ``evolve.f`` then restores ``xc = xstore`` (``restart_iter``,
    ``iter1 = iter2``) and re-calls funct3d, whose IVAC0 block performs a
    FULL NESTOR update at the restored state (``ivacskip = 0``).  The
    free-boundary cadence uses this flag to substitute ``xstore`` as the
    NESTOR source on exactly those passes, so the vacuum never consumes a
    sign-changed state.  Evaluating NESTOR on such a transient hands
    ``analyt.f``'s ``log``/``sqrt`` kernels a degenerate boundary, and the
    resulting non-finite ``bsqvac`` turns funct3d.f's recoverable restart
    into a fatal NON-FINITE FORCE EVALUATION.

    Used by the host-stepped activation passes only.  The traced steady
    vacuum lane computes the same flag from its own single per-pass
    synthesis (``_make_vacuum_lane``), which the force evaluation then
    reuses, inlining this helper there duplicated a full geometry
    synthesis inside the compiled free-lane program.
    """
    _, geometry = _geometry(state, rt, use_fft=use_fft)
    return jnp.logical_not(
        half_mesh_jacobian(geometry, s=rt.setup.s_full).jacobian_sign_changed
    )


@jax.jit
def _carried_edge_radius_lane(state: SpectralState, rt: SolverRuntime) -> Array:
    """Boundary-row ``R = R_even(ns) + R_odd(ns)`` (``sqrts(ns) = 1``).

    The carried-rbsq edge conversion at a radial transition needs only this
    angular array; eager, the full ``_geometry`` synthesis it sits on
    dispatches ~1e2 single-op XLA programs per transition.  Module-level
    ``jax.jit`` lane keyed structurally on ``rt`` (``solver._while_lane``).
    """
    _, geometry = _geometry(state, rt)
    return geometry.R_even[-1] + geometry.R_odd[-1]


@aot_lane(static_argnames=("use_fft",))
def _step_lane(carry, rt: SolverRuntime, evaluation_state: SpectralState,
               until_activation, *, use_fft: bool = False):
    """The one eqsolve force-pass lane per runtime structure.

    ``until_activation`` false: exactly one iteration, whose force pass
    evaluates ``evaluation_state`` (``carry.state`` normally; the pre-restart
    state on the VMEC2000 turn-on pass, where ``carry.state`` still evolves).
    True: iterate while the run is live and the funct3d.f activation test
    (``iter2 > 1 and fsqr + fsqz <= 1e-3``) has not fired, so the returned
    carry is the one the host driver held on entering the IVAC0 block.
    """
    def cond(loop):
        k, c = loop
        activate = (c.iteration > 1) & (c.fsqr + c.fsqz <= ACTIVATION_FSQ)
        # A pending restart pass belongs to the same iteration: always finish it.
        return jnp.where(until_activation, ~(c.done | activate), k == 0) | c.pending

    def step(loop):
        k, c = loop
        ev = _select(k == 0, evaluation_state, c.state)
        return k + 1, _make_body(rt, evaluation_state=ev, use_fft=use_fft)(c)

    return lax.while_loop(cond, step, (jnp.zeros((), jnp.int32), carry))[1]


def _step_args(carry, rt, evaluation_state=None, *, until_activation=False):
    """Arguments of :func:`_step_lane` (default: evaluate ``carry.state``).

    Leaves are committed to one device: a fresh carry is uncommitted and a
    returned one committed, and each variant lowers to its own HLO.
    """
    ev = carry.state if evaluation_state is None else evaluation_state
    return (*commit_to_single_device((carry, rt, ev)), jnp.asarray(until_activation))


# ---------------------------------------------------------------------------
# Free-boundary driver state
# ---------------------------------------------------------------------------


@dataclass
class FreeBoundaryState:
    """Host cadence state + NESTOR cache (``funct3d.f`` module variables)."""

    ivac: int = -1
    nvacskip: int = 1
    nvskip0: int = 1
    turned_on: bool = False
    banner_pending: bool = False
    delbsq: float = 1.0
    bsqvac: np.ndarray | None = None
    rbsq: np.ndarray | None = None
    # NESTOR cache (amatsav / bvecsav of scalpot.f):
    mode_matrix: Any = None
    mode_factor: Any = None
    mode_pivots: Any = None
    bvec_nonsing: Any = None
    potvac: np.ndarray | None = None
    surface_fields: Any = None
    ctor: float = 0.0
    rbtor: float = 0.0
    vacuum_calls: int = 0
    full_updates: int = 0


@dataclass(frozen=True)
class _FreeBoundaryStageResult:
    """One radial stage plus the vacuum continuation state for the next grid."""

    result: SolveResult
    vacuum: FreeBoundaryState
    continuation_state: SpectralState
    rcon0: Array
    zcon0: Array


def _vacuum_output(fb: FreeBoundaryState, basis: VacuumBasis) -> VacuumOutput | None:
    """Strip private NESTOR caches from the final public result."""
    if fb.potvac is None or fb.surface_fields is None:
        return None
    bsubu, bsubv, bsupu, bsupv = fb.surface_fields
    pot = np.asarray(fb.potvac, dtype=float).reshape(-1)
    mnpd = int(basis.mnpd)
    shape = (int(basis.ntheta3), int(basis.nzeta))
    return VacuumOutput(
        potsin=pot[:mnpd].copy(),
        potcos=(pot[mnpd:2 * mnpd].copy() if basis.lasym else None),
        xmpot=np.asarray(basis.xmpot, dtype=float).copy(),
        xnpot=(np.asarray(basis.n_raw, dtype=float) * float(basis.nfp)),
        bsubu=np.asarray(bsubu, dtype=float).reshape(shape).copy(),
        bsubv=np.asarray(bsubv, dtype=float).reshape(shape).copy(),
        bsupu=np.asarray(bsupu, dtype=float).reshape(shape).copy(),
        bsupv=np.asarray(bsupv, dtype=float).reshape(shape).copy(),
        delbsq=float(fb.delbsq),
    )


def _resolve_mgrid(inp: VmecInput, mgrid_path: str | Path | None) -> Path:
    p = Path(str(mgrid_path if mgrid_path is not None else inp.mgrid_file)).expanduser()
    return p


def _external_field_from_input(
    inp: VmecInput, mgrid_path: str | Path | None = None,
) -> MgridField:
    """Load and scale the deck's external field once for one solve/ladder."""
    return MgridField.from_input(inp, _resolve_mgrid(inp, mgrid_path))


def _mgrid_planes(external_field: Any) -> int | None:
    """Toroidal planes per field period of a tabulated field, else ``None``.

    Only :class:`~vmex.core.mgrid.MgridField`-shaped objects (a 4-D ``br``
    table ``(nextcur, kp, jz, ir)``) constrain the solver's toroidal grid;
    analytic/direct-coil fields evaluate at arbitrary angles.
    """
    br = getattr(external_field, "br", None)
    if br is None:
        return None
    shape = tuple(getattr(br, "shape", ()))
    return int(shape[1]) if len(shape) == 4 else None


def free_boundary_resolution(
    inp: VmecInput, external_field: Any, *, ns: int | None = None,
):
    """``resolution_from_input`` plus VMEC2000's mgrid angular-grid policy.

    VMEC2000 requires the solver's ``NZETA`` to divide evenly into the mgrid
    file's toroidal planes per period (``mgrid_mod.f``:
    ``MOD(np0b, nv) /= 0 -> ier_flag = 9``), its vacuum path samples the
    file planes by stride.  An incompatible pair must therefore never reach
    iteration one:

    * a deck ``NFP`` other than the table's ``nfp`` -> typed
      :class:`VmecInputError` (``nfper0 /= nfp -> ier_flag = 9``);
    * explicit incompatible ``NZETA`` -> typed :class:`VmecInputError`
      (VMEC2000 rejects the same deck before solving);
    * ``NTOR = 0`` with a one-plane (axisymmetric) table -> ``nzeta = 1``,
      whatever ``NZETA`` says (a :class:`RuntimeWarning` when an explicit
      ``NZETA > 1`` is overridden): every plane holds the same field;
    * automatic resolution (``NZETA = 0``) -> the smallest divisor of the
      table's plane count at or above the ``read_indata.f`` floor
      ``2*ntor + 4`` (e.g. a 24-plane table with ``ntor = 9`` selects 24,
      not the floor 22); when even the full plane count is below the floor,
      the table cannot support the requested mode content -> typed error
      advising a finer mgrid.
    """
    resolution = resolution_from_input(inp, ns=ns)
    kp = _mgrid_planes(external_field)
    if kp is not None and int(getattr(external_field, "nfp", inp.nfp)) != int(inp.nfp):
        raise VmecInputError(
            f"the deck's NFP = {int(inp.nfp)} differs from the mgrid table's "
            f"nfp = {int(external_field.nfp)}: the table is periodic in "
            f"2*pi/{int(external_field.nfp)}, so the plasma would see a different "
            "field. VMEC2000 stops here too (read_mgrid, ier_flag = 9)",
            hint=f"set NFP = {int(external_field.nfp)} in the deck, or regenerate the "
                 f"mgrid (MAKEGRID) with nfp = {int(inp.nfp)}")
    if kp is None or int(inp.ntor) == 0:
        # An axisymmetric table (one plane) is the same field on every
        # toroidal plane, so a solve with ``ntor = 0`` carries one: NESTOR
        # sums the toroidal images of the surface exactly there, while the
        # 2 to 4 planes of an explicit ``NZETA`` leave its kernel unresolved
        # (inconsistent vacuum field; the solve then stalls or not with the
        # rounding of the machine).  NESTOR sums 64 toroidal images only when
        # nv = 1 (precal.f; Merkel 1986, J. Comput. Phys. 66, 83).
        if kp != 1:
            return resolution
        if int(inp.nzeta) > 1:
            warnings.warn(
                f"NZETA = {int(inp.nzeta)} with an axisymmetric (one-plane) mgrid and "
                "NTOR = 0: VMEX solves with NZETA = 1, where NESTOR resolves the toroidal "
                "images of the surface exactly. VMEC2000 rejects this pairing (mgrid_mod.f, "
                "ier_flag = 9); set NZETA = 1 or 0 to silence this warning.",
                RuntimeWarning)  # one location, so a ladder warns once
        return replace(resolution, nzeta=1)
    if int(inp.nzeta) > 0:
        if kp % int(inp.nzeta) != 0:
            raise VmecInputError(
                f"NZETA = {int(inp.nzeta)} does not divide evenly into the "
                f"mgrid table's {kp} toroidal planes per period; VMEC2000 "
                "rejects this pairing before solving (mgrid_mod.f ier=9)",
                hint="set NZETA to a divisor of the mgrid plane count "
                     "(or NZETA = 0 for automatic compatible selection)",
            )
        return resolution
    floor = int(resolution.nzeta)  # 2*ntor + 4 automatic floor
    compatible = [d for d in range(1, kp + 1) if kp % d == 0 and d >= floor]
    if not compatible:
        raise VmecInputError(
            f"the mgrid table has {kp} toroidal planes per period, below "
            f"the automatic-resolution floor {floor} for NTOR = "
            f"{int(inp.ntor)}",
            hint="regenerate the mgrid with at least "
                 f"{floor} planes per period (kp a multiple works best)",
        )
    if compatible[0] != floor:
        from .errors import notice_once

        notice_once(f"nzeta-{kp}-{floor}", (
            f"NZETA = 0 with a {kp}-plane mgrid: VMEX solves with NZETA = {compatible[0]}, the smallest "
            f"divisor of the table's planes at or above 2*NTOR + 4 = {floor}. Set NZETA to choose."))
    return replace(resolution, nzeta=int(compatible[0]))


# ---------------------------------------------------------------------------
# On-device vacuum source: surface.f, tolicu.f + belicu.f, bextern.f
# ---------------------------------------------------------------------------
#
# Pure-``jnp`` so the whole per-iteration vacuum update runs as ONE jitted
# program (``_make_fused_vacuum``) with no NumPy<->JAX round-trips.


def _edge_fourier(state: SpectralState, rt: SolverRuntime):
    """Edge-row wout-convention coefficients (``convert.f`` before vacuum)."""
    from .residuals import m1_constrained_to_physical
    from .transforms import physical_to_internal_scale

    setup = rt.setup
    R_cos, Z_sin, R_sin, Z_cos = m1_constrained_to_physical(
        state.R_cos, state.Z_sin, state.R_sin, state.Z_cos,
        modes=rt.modes, lthreed=setup.lthreed, lasym=setup.lasym,
        lconm1=setup.lconm1,
    )
    scale = jnp.asarray(1.0 / physical_to_internal_scale(rt.modes, rt.trig))
    rmnc = R_cos[-1] * scale
    zmns = Z_sin[-1] * scale
    if setup.lasym:
        return rmnc, zmns, R_sin[-1] * scale, Z_cos[-1] * scale
    return rmnc, zmns, None, None


def _warn_outside_grid(state: SpectralState, rt: SolverRuntime, field: Any) -> None:
    """VMEC2000 ``becoil.f`` warning when the boundary leaves the mgrid box.

    Interpolation clamps R and Z to the table, so a boundary outside it sees
    a constant edge field; VMEC2000 says so ("Plasma Boundary exceeded Vacuum
    Grid Size" with the offending extremes), and so does VMEX.
    """
    if not all(hasattr(field, k) for k in ("rmin", "rmax", "zmin", "zmax")):
        return
    rmnc, zmns, rmns, zmnc = _edge_fourier(state, rt)
    theta = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    zeta = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    angle = (np.asarray(rt.modes.m)[:, None, None] * theta[None, :, None]
             - np.asarray(rt.modes.n)[:, None, None] * zeta[None, None, :])
    cos, sin = np.cos(angle), np.sin(angle)
    R = np.tensordot(rmnc, cos, 1) + (0.0 if rmns is None else np.tensordot(rmns, sin, 1))
    Z = np.tensordot(zmns, sin, 1) + (0.0 if zmnc is None else np.tensordot(zmnc, cos, 1))
    out = [f"{name} {value:.4g} m is {abs(value - edge):.3g} m {side} {name}{'min' if side == 'below' else 'max'} = {edge:.4g} m"
           for name, value, edge, side in (("R", R.min(), field.rmin, "below"), ("R", R.max(), field.rmax, "above"),
                                           ("Z", Z.min(), field.zmin, "below"), ("Z", Z.max(), field.zmax, "above"))
           if (value < edge if side == "below" else value > edge)]
    if out:
        warnings.warn(
            "Plasma Boundary exceeded Vacuum Grid Size: " + "; ".join(out)
            + f". The mgrid spans R in [{field.rmin:.4g}, {field.rmax:.4g}] m, Z in "
            f"[{field.zmin:.4g}, {field.zmax:.4g}] m and is clamped at its edge outside "
            "(VMEC2000 becoil.f), so the vacuum field there is wrong. Regenerate the mgrid "
            "with a larger box, or check EXTCUR and PHIEDGE if the plasma grew unexpectedly.",
            stacklevel=2)


def boundary_from_coefficients(rmnc, zmns, rmns, zmnc, *, modes: ModeTable,
                               basis: VacuumBasis) -> VacuumBoundary:
    """Sample the boundary surface on the NESTOR grid (``surface.f``).

    ``rmnc``... are wout-convention edge coefficients over the signed
    ``modes`` table (``rmns``/``zmnc`` may be ``None`` without LASYM).
    ``xn = n*nfp`` and the geometric toroidal angle is ``phi = zeta*onp``,
    so all v-derivatives are geometric-phi derivatives, exactly as
    ``surface.f``; using ``zeta`` directly would double-count nfp.
    """
    # The (theta, zeta) grid is a tensor product, so cos/sin(m*theta - xn*phi)
    # separate into theta and phi tables that are NumPy constants: every
    # derivative sum is then two small matmuls, with no per-call
    # transcendentals or (points x modes) temporaries.
    nt, nz = int(basis.ntheta3), int(basis.nzeta)
    xm_np = np.asarray(modes.m, dtype=float)
    xn_np = np.asarray(modes.n, dtype=float) * float(basis.nfp)
    th_u = np.asarray(basis.theta, dtype=float).reshape(nt, nz)[:, 0]
    ph_u = np.asarray(basis.zeta, dtype=float).reshape(nt, nz)[0, :] * float(basis.onp)
    ca, sa = (jnp.asarray(f(th_u[:, None] * xm_np[None, :])) for f in (np.cos, np.sin))
    cb, sb = (jnp.asarray(f(ph_u[:, None] * xn_np[None, :])) for f in (np.cos, np.sin))
    xm, xn = jnp.asarray(xm_np), jnp.asarray(xn_np)

    def cos_syn(w):  # sum_k w_k cos(arg_ik): (o, nm) -> (o, nt, nz)
        return (w[:, None, :] * ca) @ cb.T + (w[:, None, :] * sa) @ sb.T

    def sin_syn(w):  # sum_k w_k sin(arg_ik)
        return (w[:, None, :] * sa) @ cb.T - (w[:, None, :] * ca) @ sb.T

    rc = jnp.asarray(rmnc)
    zs = jnp.asarray(zmns)
    # Outputs [R, Zu, Zv, ruu, ruv, rvv] are cosine sums of these weights and
    # [Z, Ru, Rv, zuu, zuv, zvv] sine sums.
    cos_w = [rc, xm * zs, -xn * zs, -(xm * xm) * rc, (xm * xn) * rc, -(xn * xn) * rc]
    sin_w = [zs, -xm * rc, xn * rc, -(xm * xm) * zs, (xm * xn) * zs, -(xn * xn) * zs]
    if rmns is not None and zmnc is not None:
        rs = jnp.asarray(rmns)
        zc = jnp.asarray(zmnc)
        cos_w += [zc, xm * rs, -xn * rs, -(xm * xm) * zc, (xm * xn) * zc, -(xn * xn) * zc]
        sin_w += [rs, -xm * zc, xn * zc, -(xm * xm) * rs, (xm * xn) * rs, -(xn * xn) * rs]
    cs = cos_syn(jnp.stack(cos_w))
    sn = sin_syn(jnp.stack(sin_w))
    if len(cos_w) == 12:
        cc, cs_x = cs[:6], cs[6:]
        sn_s, sn_c = sn[:6], sn[6:]
        cs, sn = cc + sn_c, sn_s + cs_x
    R, Zu, Zv, ruu, ruv, rvv = cs
    Z, Ru, Rv, zuu, zuv, zvv = sn
    shape = (nt, nz)
    return VacuumBoundary(
        R=R.reshape(shape), Z=Z.reshape(shape),
        Ru=Ru.reshape(shape), Zu=Zu.reshape(shape),
        Rv=Rv.reshape(shape), Zv=Zv.reshape(shape),
        ruu=ruu.reshape(shape), ruv=ruv.reshape(shape), rvv=rvv.reshape(shape),
        zuu=zuu.reshape(shape), zuv=zuv.reshape(shape), zvv=zvv.reshape(shape),
    )


def _filament_trig(basis: VacuumBasis):
    """``tolicu.f`` per-period and segment trig tables (NumPy)."""
    nv = int(basis.nzeta)
    nfp = max(1, int(basis.nfp))
    nvper = 64 if nv == 1 else nfp
    alvp = (2.0 * np.pi / float(max(1, nv))) / float(nfp)
    alp_per = 2.0 * np.pi / float(nvper)
    k, p = np.arange(nv, dtype=float), np.arange(nvper, dtype=float)
    return (nv, nvper, np.cos(alvp * k), np.sin(alvp * k),
            np.cos(alp_per * p), np.sin(alp_per * p))


def _axis_current_tables(basis: VacuumBasis) -> dict[str, Any]:
    """Static filament tables for :func:`_axis_current_field` (``tolicu.f``)."""
    nv, nvper, cosuv, sinuv, cosper, sinper = _filament_trig(basis)
    return {
        "nv": nv, "nvper": nvper,
        "cosuv": jnp.asarray(cosuv), "sinuv": jnp.asarray(sinuv),
        "cosper": jnp.asarray(cosper), "sinper": jnp.asarray(sinper),
    }


def _axis_current_field(R, Z, axis_r, axis_z, current, tables: dict[str, Any]):
    """Biot-Savart field of the net toroidal current on the axis (``tolicu.f`` + ``belicu.f``).

    The ``nvper*nzeta`` replicated nodes are all distinct (non-degenerate
    axis, checked by :func:`_assert_static_filament_topology`) and the loop is
    closed by appending the first node; ``eps_sq`` regularizes the LIBSTELL
    ``bsc_b`` segment kernel.  ``current`` is the filament current
    ``ctor / mu0`` (``bcovar.f`` sign convention, as ``tolicu.f``).
    """
    nv = int(tables["nv"])
    nvper = int(tables["nvper"])
    cosuv = tables["cosuv"]
    sinuv = tables["sinuv"]
    cosper = tables["cosper"]
    sinper = tables["sinper"]
    ar = jnp.reshape(axis_r, (-1,))
    az = jnp.reshape(axis_z, (-1,))
    x0 = ar * cosuv
    y0 = ar * sinuv
    xper = cosper[:, None] * x0[None, :] - sinper[:, None] * y0[None, :]
    yper = sinper[:, None] * x0[None, :] + cosper[:, None] * y0[None, :]
    zper = jnp.broadcast_to(az[None, :], (nvper, nv))
    xpts = jnp.stack([xper.reshape(-1), yper.reshape(-1), zper.reshape(-1)], axis=0)
    xnod = jnp.concatenate([xpts, xpts[:, :1]], axis=1)  # bsc: close the loop
    dxnod = xnod[:, 1:] - xnod[:, :-1]
    lsqnod = jnp.sum(dxnod * dxnod, axis=0)
    eps = float(np.finfo(float).eps)
    tiny = float(np.finfo(float).tiny)
    eps_sq = jnp.maximum(eps * jnp.min(jnp.where(lsqnod > 0.0, lsqnod, jnp.inf)), tiny)
    ntheta = int(R.shape[0])
    cos1 = jnp.broadcast_to(cosuv[None, :], (ntheta, nv)).reshape(-1)
    sin1 = jnp.broadcast_to(sinuv[None, :], (ntheta, nv)).reshape(-1)
    rp = jnp.reshape(R, (-1,))
    # Component-wise (points, nodes) arrays: no (points, nodes, 3) stacks or
    # jnp.cross temporaries, so XLA fuses each node sum into one loop.
    rvx = (rp * cos1)[:, None] - xnod[0][None, :]
    rvy = (rp * sin1)[:, None] - xnod[1][None, :]
    rvz = jnp.reshape(Z, (-1,))[:, None] - xnod[2][None, :]
    capR = jnp.sqrt(jnp.maximum(eps_sq, rvx * rvx + rvy * rvy + rvz * rvz))
    R1p2 = capR[:, :-1] + capR[:, 1:]
    denom = jnp.maximum(R1p2 * R1p2 - lsqnod[None, :], eps_sq)
    Rfactor = 2.0 * R1p2 / (capR[:, :-1] * capR[:, 1:] * denom)
    dx, dy, dz = dxnod[0][None, :], dxnod[1][None, :], dxnod[2][None, :]
    rx, ry, rz = rvx[:, :-1], rvy[:, :-1], rvz[:, :-1]
    scale = current * 1.0e-7
    bx = scale * jnp.sum((dy * rz - dz * ry) * Rfactor, axis=1)
    by = scale * jnp.sum((dz * rx - dx * rz) * Rfactor, axis=1)
    bz = scale * jnp.sum((dx * ry - dy * rx) * Rfactor, axis=1)
    br = cos1 * bx + sin1 * by
    bp = -sin1 * bx + cos1 * by
    return (br.reshape((ntheta, nv)), bp.reshape((ntheta, nv)),
            bz.reshape((ntheta, nv)))


def _external_field_channels(boundary: VacuumBoundary, br, bp, bz, *,
                                 basis: VacuumBasis, signgs: int):
    """``bextern.f``: covariant components, normal source, and metric.

    Returns ``bexu/bexv`` (covariant, geometric-phi convention), ``bexni``
    (the weighted normal source ``-B.n * wint * (2*pi)^2``), and the
    physical surface metric ``guu/guv/gvv``.
    """
    R = boundary.R
    Ru = boundary.Ru
    Zu = boundary.Zu
    Rv = boundary.Rv
    Zv = boundary.Zv
    sgn = float(int(signgs))
    snr = sgn * R * Zu
    snv = sgn * (Ru * Zv - Rv * Zu)
    snz = -sgn * R * Ru
    bexu = Ru * br + Zu * bz
    bexv = Rv * br + Zv * bz + R * bp
    bexn = -(br * snr + bp * snv + bz * snz)
    wint2 = jnp.asarray(np.asarray(basis.wint, dtype=float).reshape((
        int(basis.ntheta3), int(basis.nzeta))))
    bexni = bexn * wint2 * ((2.0 * np.pi) ** 2)
    return {
        "bexu": bexu, "bexv": bexv, "bexn": bexn, "bexni": bexni,
        "guu": Ru * Ru + Zu * Zu,
        "guv": Ru * Rv + Zu * Zv,
        "gvv": R * R + Rv * Rv + Zv * Zv,
    }


@dataclass(frozen=True, eq=False)
class FusedVacuum:
    """Jitted whole-pipeline NESTOR update closures.

    ``full(state, rt, field)`` and ``skip(state, rt, field, bvec_nonsing,
    mode_factor, mode_pivots)`` each run the full per-iteration vacuum update
    as one jitted program. On GPU, only NESTOR's small dense
    assembly/factor/solve is CPU-sharded; plasma geometry, external field,
    surface fields, and the returned cache stay on the accelerator.

    ``cache_key`` is the owning ``_VACUUM_EXECUTABLE_CACHE`` key (set by
    :func:`_vacuum_executables`): the prefetch registry uses it to tell apart
    same-shaped closures built for different resolutions/signs, so a
    background-compiled executable can never be consumed by a different
    NESTOR program.
    """

    full: Any
    skip: Any
    bsq: Any
    bsq_edge: Any = None
    cache_key: Any = None
    solve_device: Any = None


def _make_fused_vacuum(basis: VacuumBasis, *, modes: ModeTable, signgs: int,
                       solver_vac, axis_r0, axis_z0, solve_device=None,
                       output_device=None) -> FusedVacuum:
    """Build the jitted full/skip whole-pipeline vacuum updates for one basis."""
    axis_tb = _axis_current_tables(basis)
    _assert_static_filament_topology(basis, axis_r0, axis_z0)
    shape = (int(basis.ntheta3), int(basis.nzeta))
    phi_geom = jnp.asarray(
        (np.asarray(basis.zeta, dtype=float) * float(basis.onp)).reshape(shape)
    )
    wint2 = jnp.asarray(np.asarray(basis.wint, dtype=float).reshape(shape))
    two_pi = 2.0 * float(np.pi)
    sgn = float(int(signgs))

    def _move(tree, device):
        if device is None:
            return tree
        return jax.tree.map(lambda x: jax.device_put(x, device), tree)

    def _solve_full(boundary, bexni):
        boundary, bexni = _move((boundary, bexni), solve_device)
        (potvac, mode_matrix, *_), cache = solver_vac.full_cached(boundary, bexni)
        return _move((potvac, mode_matrix, *cache), output_device)

    def _solve_skip(boundary, bexni, bvec_nonsing, mode_factor, mode_pivots):
        boundary, bexni, bvec_nonsing, mode_factor, mode_pivots = _move(
            (boundary, bexni, bvec_nonsing, mode_factor, mode_pivots),
            solve_device,
        )
        potvac, _ = solver_vac.skip_cached(
            boundary, bexni, VacuumSkipCache(mode_factor, mode_pivots, bvec_nonsing)
        )
        return _move(potvac, output_device)

    def _pipeline(field, boundary, ctor, axis_r, axis_z):
        br_c, bp_c, bz_c = field.b_cyl(boundary.R, phi_geom, boundary.Z)
        br_a, bp_a, bz_a = _axis_current_field(
            boundary.R, boundary.Z, axis_r, axis_z, ctor / MU0, axis_tb
        )
        ext = _external_field_channels(
            boundary, br_c + br_a, bp_c + bp_a, bz_c + bz_a,
            basis=basis, signgs=signgs,
        )
        return ext

    def _diagnostics(bsqvac, bsubu_s, bsubv_s, bsq3, pres_ns, rt):
        gcon_edge = bsqvac + pres_ns * jnp.asarray(rt.presf_ns_scale)
        delbsq_num = jnp.sum(jnp.abs(gcon_edge - bsq3) * wint2)
        delbsq_den = jnp.sum(bsq3 * wint2)
        bsubuvac = jnp.sum(bsubu_s * wint2) * sgn * two_pi
        bsubvvac = jnp.sum(bsubv_s * wint2)
        return delbsq_num, delbsq_den, bsubuvac, bsubvvac

    def _full(state: SpectralState, rt: SolverRuntime, field: MgridField):
        ctor, rbtor, axis_r, axis_z, bsq3, pres_ns = _vacuum_scalars(state, rt)
        rmnc, zmns, rmns, zmnc = _edge_fourier(state, rt)
        boundary = boundary_from_coefficients(
            rmnc, zmns, rmns, zmnc, modes=modes, basis=basis
        )
        ext = _pipeline(field, boundary, ctor, axis_r, axis_z)
        (potvac, mode_matrix, mode_factor, mode_pivots,
         bvec_nonsing) = _solve_full(
            boundary, ext["bexni"],
        )
        bsqvac, bsubu_s, bsubv_s, bsupu_s, bsupv_s = vacuum_channels(
            basis=basis, potvac=potvac, bexu=ext["bexu"], bexv=ext["bexv"],
            guu=ext["guu"], guv=ext["guv"], gvv=ext["gvv"],
        )
        delbsq_num, delbsq_den, bsubuvac, bsubvvac = _diagnostics(
            bsqvac, bsubu_s, bsubv_s, bsq3, pres_ns, rt
        )
        return {
            "bsqvac": bsqvac, "ctor": ctor, "rbtor": rbtor, "potvac": potvac,
            "rbsq": (bsqvac + pres_ns * jnp.asarray(rt.presf_ns_scale))
                    * boundary.R / jnp.asarray(rt.setup.hs),
            "mode_matrix": mode_matrix, "mode_factor": mode_factor,
            "mode_pivots": mode_pivots, "bvec_nonsing": bvec_nonsing,
            "surface_fields": (bsubu_s, bsubv_s, bsupu_s, bsupv_s),
            "delbsq_num": delbsq_num, "delbsq_den": delbsq_den,
            "bsubuvac": bsubuvac, "bsubvvac": bsubvvac,
        }

    def _skip(state: SpectralState, rt: SolverRuntime, field: MgridField,
              bvec_nonsing, mode_factor, mode_pivots):
        ctor, rbtor, axis_r, axis_z, bsq3, pres_ns = _vacuum_scalars(state, rt)
        rmnc, zmns, rmns, zmnc = _edge_fourier(state, rt)
        boundary = boundary_from_coefficients(
            rmnc, zmns, rmns, zmnc, modes=modes, basis=basis
        )
        ext = _pipeline(field, boundary, ctor, axis_r, axis_z)
        potvac = _solve_skip(
            boundary, ext["bexni"], bvec_nonsing, mode_factor, mode_pivots
        )
        bsqvac, bsubu_s, bsubv_s, bsupu_s, bsupv_s = vacuum_channels(
            basis=basis, potvac=potvac, bexu=ext["bexu"], bexv=ext["bexv"],
            guu=ext["guu"], guv=ext["guv"], gvv=ext["gvv"],
        )
        delbsq_num, delbsq_den, bsubuvac, bsubvvac = _diagnostics(
            bsqvac, bsubu_s, bsubv_s, bsq3, pres_ns, rt
        )
        return {
            "bsqvac": bsqvac, "ctor": ctor, "rbtor": rbtor, "potvac": potvac,
            "rbsq": (bsqvac + pres_ns * jnp.asarray(rt.presf_ns_scale))
                    * boundary.R / jnp.asarray(rt.setup.hs),
            "surface_fields": (bsubu_s, bsubv_s, bsupu_s, bsupv_s),
            "delbsq_num": delbsq_num, "delbsq_den": delbsq_den,
            "bsubuvac": bsubuvac, "bsubvvac": bsubvvac,
        }

    def _bsq_edge(rmnc, zmns, rmns, zmnc, ctor, axis_r, axis_z,
                  field: MgridField):
        """Edge ``0.5|B|²`` as a function of NESTOR's own plasma inputs.

        The plasma reaches NESTOR only through the edge Fourier coefficients,
        the enclosed toroidal current and the magnetic axis.  Exposing that
        map lets the implicit adjoint build one dense response to those few
        inputs and replace every later NESTOR reverse sweep by a multiply.
        """
        boundary = boundary_from_coefficients(
            rmnc, zmns, rmns, zmnc, modes=modes, basis=basis
        )
        ext = _pipeline(field, boundary, ctor, axis_r, axis_z)
        potvac = _solve_full(boundary, ext["bexni"])[0]
        return vacuum_channels(
            basis=basis, potvac=potvac, bexu=ext["bexu"], bexv=ext["bexv"],
            guu=ext["guu"], guv=ext["guv"], gvv=ext["gvv"],
        )[0]

    def _bsq(state: SpectralState, rt: SolverRuntime, field: MgridField):
        """Only the converged edge ``0.5|B|²`` needed by implicit AD."""
        ctor, _, axis_r, axis_z, _, _ = _vacuum_scalars(state, rt)
        rmnc, zmns, rmns, zmnc = _edge_fourier(state, rt)
        return _bsq_edge(rmnc, zmns, rmns, zmnc, ctor, axis_r, axis_z, field)

    return FusedVacuum(
        full=jax.jit(_full), skip=jax.jit(_skip), bsq=jax.jit(_bsq),
        bsq_edge=jax.jit(_bsq_edge), solve_device=solve_device,
    )


def _assert_static_filament_topology(basis: VacuumBasis, axis_r0, axis_z0) -> None:
    """Guard the static-topology assumption of :func:`_axis_current_field`.

    ``tolicu.f``'s ``bsc_construct`` drops a node equal to the last kept one
    and closes the loop; the fused path assumes every replicated node is kept
    and the loop needs closing (true for any non-degenerate axis on
    ``nzeta > 1``).  Raises if a deck ever violates it.
    """
    _nv, nvper, cosuv, sinuv, cosper, sinper = _filament_trig(basis)
    ar = np.asarray(axis_r0, dtype=float).reshape(-1)
    az = np.asarray(axis_z0, dtype=float).reshape(-1)
    x0, y0 = ar * cosuv, ar * sinuv
    xpts = np.stack([
        (cosper[:, None] * x0 - sinper[:, None] * y0).reshape(-1),
        (sinper[:, None] * x0 + cosper[:, None] * y0).reshape(-1),
        np.broadcast_to(az, (nvper, az.size)).reshape(-1),
    ])
    step = np.diff(xpts, axis=1)
    kept = 1 + int(np.count_nonzero(np.sum(step * step, axis=0)))
    gap = xpts[:, -1] - xpts[:, 0]
    closed = float(gap @ gap) != 0.0
    if kept != xpts.shape[1] or not closed:
        raise NotImplementedError(
            "fused axis-current filament requires a non-degenerate axis "
            f"(kept {kept}/{xpts.shape[1]} nodes, closed={closed})"
        )


#: Structural executable reuse for the fused vacuum program, mirroring
#: ``solver._static_tables``: repeated free-boundary solves at one resolution
#: (the warm benchmark's second solve, hot restarts, optimization iterates)
#: reuse ONE compiled NESTOR fused program instead of recompiling the
#: greenf/analyt/solve kernels (~5 s on CPU) every solve. Keyed on
#: resolution/sign/device structure; the boundary/profile/mgrid values
#: enter the jitted program as traced arguments, so one executable serves every
#: solve at a given resolution.  The third element is the jitted steady-state
#: free-boundary loop (:func:`_make_vacuum_lane`) built over the same fused
#: vacuum closures.
_VACUUM_EXECUTABLE_CACHE: dict[
    tuple[Any, ...], tuple[VacuumBasis, FusedVacuum, Any]
] = {}


def _vacuum_executables(resolution, *, mf: int, nf: int, signgs: int, wint,
                        modes: ModeTable, axis_r0, axis_z0,
                        use_fft: bool = False,
                        solve_on_plasma_device: bool = False,
                        ) -> tuple[VacuumBasis, FusedVacuum, Any]:
    """Return the cached ``(basis, fused vacuum, steady lane)`` for one resolution/signgs.

    ``wint``/``modes`` are resolution-determined build inputs consumed only on
    a cache miss.  The dynamic axis is validated on every call.  ``use_fft``
    is part of the cache key: the steady vacuum lane bakes the synthesis
    kernel into its traced body, so the two kernels must never share an
    executable.
    """
    plasma_device = next(iter(jnp.asarray(axis_r0).devices()))
    solve_device = None if solve_on_plasma_device else (
        jax.local_devices(backend="cpu")[0] if plasma_device.platform == "gpu" else None
    )
    key = (
        resolution, int(signgs), int(mf), int(nf), bool(use_fft),
        bool(solve_on_plasma_device),
        str(plasma_device), str(solve_device),
    )
    cached = _VACUUM_EXECUTABLE_CACHE.get(key)
    if cached is not None:
        _assert_static_filament_topology(cached[0], axis_r0, axis_z0)
        return cached
    if solve_device is not None:
        from .errors import notice_once

        notice_once("nestor-cpu", "the plasma runs on the GPU and NESTOR's dense vacuum solve on the CPU; "
                    "no argument changes this placement.")
    basis = vacuum_basis(
        mf=int(mf), nf=int(nf), ntheta3=int(resolution.ntheta3),
        nzeta=int(resolution.nzeta), nfp=int(resolution.nfp),
        lasym=bool(resolution.lasym), wint=wint,
    )
    solver_vac = make_vacuum_solver(basis, signgs=int(signgs))
    fused = _make_fused_vacuum(
        basis, modes=modes, signgs=int(signgs), solver_vac=solver_vac,
        axis_r0=axis_r0, axis_z0=axis_z0, solve_device=solve_device,
        output_device=plasma_device if solve_device is not None else None,
    )
    # The key determines every closed-over table, so the full update reloads
    # across processes like the vacuum lane built on it.
    fused = replace(fused, cache_key=key,
                    full=AotLane(fused.full.__wrapped__, identity=repr(key)))
    lane = _make_vacuum_lane(fused, use_fft=use_fft)
    _VACUUM_EXECUTABLE_CACHE[key] = (basis, fused, lane)
    return basis, fused, lane


#: Relative tolerance of VMEC++'s ``VAC-VMEC I_TOR MISMATCH`` check on
#: ``|ctor - bsubuvac| / |rbtor|``.
ITOR_MISMATCH_TOL = 1.0e-2


def _warn_itor_mismatch(ctor: float, bsubuvac: float, rbtor: float) -> bool:
    """Warn when the vacuum poloidal circulation disagrees with the plasma current.

    Ampere's law on the plasma boundary fixes the circulation of the vacuum
    field (``bsubuvac``, the ``2*pi * a * -BPOL(vac)`` banner value) to the
    toroidal current the plasma carries (``ctor``, the ``TOROIDAL CURRENT``
    value), both in the units of ``rbtor``.  A larger disagreement means the
    mgrid is not a vacuum field outside the boundary: the boundary encloses a
    coil, the table carries a plasma or net toroidal current, or ``EXTCUR`` or
    ``CURTOR`` is wrong.  VMEC++ stops there (``VAC-VMEC I_TOR MISMATCH``);
    VMEX warns, so a run that VMEC2000 accepts is not changed.  Returns whether
    it warned.
    """

    if not (np.isfinite(ctor) and np.isfinite(bsubuvac) and np.isfinite(rbtor)) or rbtor == 0.0:
        return False
    mismatch = abs((ctor - bsubuvac) / rbtor)
    if mismatch <= ITOR_MISMATCH_TOL:
        return False
    fac = 1.0e-6 / MU0  # to MA, as in the vacuum banner
    warnings.warn(
        f"VAC-VMEC I_TOR MISMATCH: the vacuum field circulation 2*pi*a*-BPOL(vac) = "
        f"{bsubuvac * fac:.3e} MA differs from the TOROIDAL CURRENT = {ctor * fac:.3e} MA "
        f"by {100.0 * mismatch:.2f}% of R*BTOR(plasma) (tolerance "
        f"{100.0 * ITOR_MISMATCH_TOL:.0f}%; VMEC++ stops here). The mgrid is not a pure "
        "vacuum field outside the boundary: the boundary may enclose a coil, the table may "
        "carry a net toroidal current, or EXTCUR/CURTOR may be wrong.",
        stacklevel=2)
    return True


def _vacuum_step(
    *,
    carry,
    rt: SolverRuntime,
    fb: FreeBoundaryState,
    basis: VacuumBasis,
    fused_vac: FusedVacuum,
    field: MgridField,
    ivacskip: int,
    emit,
    verbose: bool,
) -> Array:
    """One NESTOR update (``vacuum.f``): returns ``bsqvac`` on the grid (device).

    The whole update runs as one jitted program (:class:`FusedVacuum`). On a
    GPU lane the dense NESTOR block is CPU-sharded, while ``bsqvac`` and the
    cached matrix/factor/RHS stay on the selected plasma device across
    iterations. Only a few diagnostic scalars reach Python.
    """
    ns_notice = int(rt.resolution.ns)
    if (
        int(ivacskip) == 0
        or fb.mode_matrix is None
        or fb.mode_factor is None
        or fb.mode_pivots is None
    ):
        if fused_vac.cache_key is None:
            out = fused_vac.full(carry.state, rt, field)
        else:
            out = _call_lane(
                ("fb_vacfull", fused_vac.cache_key),
                fused_vac.full, (carry.state, rt, field),
                notice=(emit, ns_notice, "NESTOR full-update")
                if verbose else None,
            )
        fb.mode_matrix = out["mode_matrix"]
        fb.mode_factor = out["mode_factor"]
        fb.mode_pivots = out["mode_pivots"]
        fb.bvec_nonsing = out["bvec_nonsing"]
        fb.full_updates += 1
    else:
        skip_args = (carry.state, rt, field, fb.bvec_nonsing,
                     fb.mode_factor, fb.mode_pivots)
        if fused_vac.cache_key is None:
            out = fused_vac.skip(*skip_args)
        else:
            out = _call_lane(
                ("fb_vacskip", fused_vac.cache_key),
                fused_vac.skip, skip_args,
                notice=(emit, ns_notice, "NESTOR skip-update")
                if verbose else None,
            )
    bsqvac = out["bsqvac"]
    fb.rbsq = out["rbsq"]
    fb.potvac = out["potvac"]
    fb.surface_fields = out["surface_fields"]
    fb.ctor = float(out["ctor"])
    fb.rbtor = float(out["rbtor"])
    fb.vacuum_calls += 1

    if fb.ivac == 0:
        # vacuum.f first-call block: promote ivac and print grid/current info.
        fb.ivac = 1
        if fb.rbtor * float(out["bsubvvac"]) < 0.0:  # vacuum.f: rbtor*bsubvvac < 0
            raise VmecError(
                WERROR_MESSAGES[PHIEDGE_ERROR_FLAG],
                hint=(f"R * BTOR(plasma) = {fb.rbtor:.3e} (set by the sign of PHIEDGE) opposes "
                      f"R * BTOR(vac) = {float(out['bsubvvac']):.3e} from the coils, so the plasma "
                      "toroidal flux points against the coil field (VMEC2000 vacuum.f, ier_flag 7). "
                      "Flip the sign of PHIEDGE, or of the toroidal-field coil currents in EXTCUR"),
                ier_flag=PHIEDGE_ERROR_FLAG)
        _warn_itor_mismatch(fb.ctor, float(out["bsubuvac"]), fb.rbtor)
        if verbose:
            emit(
                f"\n  In VACUUM, np = {basis.nfp:2d}  mf = {basis.mf:2d}  nf = {basis.nf:2d}"
                f" nu = {basis.nu_full:2d}  nv = {basis.nzeta:4d}\n"
            )
            fac = 1.0e-6 / MU0
            emit(
                f"  2*pi * a * -BPOL(vac) = {float(out['bsubuvac'])*fac:10.2E}"
                f" TOROIDAL CURRENT = {fb.ctor*fac:10.2E}\n"
                f"  R * BTOR(vac) = {float(out['bsubvvac']):10.2E}"
                f" R * BTOR(plasma) = {fb.rbtor:10.2E}\n"
            )

    # DEL-BSQ diagnostic (funct3d.f dbsq + printout.f delbsq).
    den = float(out["delbsq_den"])
    if den != 0.0:
        fb.delbsq = float(out["delbsq_num"]) / den
    fb.bsqvac = bsqvac
    return bsqvac


def _last_half_flux(inp: VmecInput, ns: int):
    """Flux ``min(torflux(s), 1)`` of the last half-mesh surface, where ``pres(ns)`` is evaluated."""
    return jnp.minimum(_torflux_functions(inp.aphi)[0](1.0 / float(ns - 1) * (float(ns) - 1.5)), 1.0)


def _presf_ns_scale(inp: VmecInput, ns: int) -> float:
    """``presf_ns = pmass(1)/pmass(tf) * pres(ns)`` with the flux ``tf`` of ``pres(ns)``.

    ``pmass`` is held beyond ``spres_ped``, as in ``pres(ns)``, so a pedestal
    reaches the edge.  funct3d.f leaves the pedestal out and takes ``pmass``
    at the mesh position ``hs*(ns-1.5)``; both are the same for the default
    ``APHI`` and ``spres_ped``.
    """
    sedge = _last_half_flux(inp, ns)
    kwargs = dict(pres_scale=float(inp.pres_scale), bloat=float(inp.bloat),
                  spres_ped=float(inp.spres_ped))
    p_edge = float(np.asarray(_profiles.pressure(
        inp.pmass_type, inp.am, inp.am_aux_s, inp.am_aux_f, sedge, **kwargs)))
    if p_edge == 0.0:
        return 0.0
    p_one = float(np.asarray(_profiles.pressure(
        inp.pmass_type, inp.am, inp.am_aux_s, inp.am_aux_f, 1.0, **kwargs)))
    return p_one / p_edge


def _presf_ns_scale_traceable(params, inp: VmecInput, ns: int):
    """:func:`_presf_ns_scale` as a function of the differentiated parameters.

    The ratio is smooth in ``am`` and ``pres_scale``, both
    :class:`~vmex.core.implicit.ImplicitParams` fields, so the adjoint lanes
    need it traced; only ``pmass_type``, the spline knots and ``bloat`` are
    static.
    """
    sedge = _last_half_flux(inp, ns)
    kwargs = dict(pres_scale=params.pres_scale, bloat=float(inp.bloat),
                  spres_ped=float(inp.spres_ped))
    p_edge = _profiles.pressure(inp.pmass_type, params.am, inp.am_aux_s,
                                inp.am_aux_f, sedge, **kwargs)
    p_one = _profiles.pressure(inp.pmass_type, params.am, inp.am_aux_s,
                               inp.am_aux_f, 1.0, **kwargs)
    # A vanishing edge pressure is the two_power family's p(1) = 0, where the
    # scale is zero by definition; the safe denominator keeps the derivative
    # finite there.
    nonzero = p_edge != 0.0
    return jnp.where(nonzero, p_one / jnp.where(nonzero, p_edge, 1.0), 0.0)


# ---------------------------------------------------------------------------
# Overlapped lane compilation (free-boundary compile scheduling)
# ---------------------------------------------------------------------------
#
# A cold free-boundary rung pays a SERIAL chain of lane compiles: the first
# force pass and pre-activation loop (both ``_step_lane``), the fused
# NESTOR full update, the turn-on pass, and finally the steady-state vacuum
# loop — each blocking iteration progress while it builds.  Every one of
# those structures is known the moment the stage's runtimes exist (the
# activation ITERATION is runtime-dependent, the lane STRUCTURES are not),
# so a background thread AOT-compiles the post-entry lanes while the main
# thread compiles/runs the entry phase, and the multigrid driver prefetches
# the next rung's whole set while the current rung iterates — the
# free-boundary counterpart of ``solver._prefetch_block_lane``.
#
# The standalone :class:`jax.stages.Compiled` objects live in the solver's
# shared ``_LANE_EXECUTABLES`` registry, keyed on ``(tag, treedef,
# leaf-avals)`` where the tag carries the lane name plus — for the
# per-basis NESTOR closures — the owning ``_VACUUM_EXECUTABLE_CACHE`` key,
# so same-shaped programs with different baked constants can never be
# confused.  Consumption (:func:`_call_lane`) warns and falls back to the
# ordinary jitted lane on any mismatch.  This is cache warming only: a
# prefetched executable is XLA output for the IDENTICAL lowering, so every
# iteration is bit-for-bit the on-demand result.  Standalone executables
# survive ``jax.clear_caches()`` (the driver's ``release_stage_cache``
# point), and consumed ones are dropped there by the shared
# ``solver._release_used_lane_executables``.

#: Cheap proxy keys of stage lane-sets a prefetch thread was already
#: launched for in this process (mirrors ``multigrid._PREFETCH_ATTEMPTED``).
_FB_PREFETCH_ATTEMPTED: set = set()

#: Keys whose background compile is currently in flight, mapped to the event
#: set when it finishes.  Serves two purposes: duplicate-launch suppression
#: between the within-stage and next-rung prefetch threads, and the
#: join-in-progress path of :func:`_call_lane` — a background compile that
#: started EARLIER always finishes before a fresh main-thread compile of the
#: same lowering would, so the main thread waits for it instead of
#: duplicating the work.
_FB_INFLIGHT: dict = {}
_FB_LOCK = threading.Lock()


def _fb_lane_signature(tag: Any, args: tuple) -> tuple:
    """Structural key of one ``lane(*args)`` call (tag + treedef + avals)."""
    leaves, treedef = jax.tree_util.tree_flatten(args)
    return (tag, treedef, tuple(_leaf_signature(leaf) for leaf in leaves))


def _call_lane(tag: Any, lane: Any, args: tuple,
               static: dict[str, Any] | None = None,
               *, notice: tuple | None = None) -> Any:
    """Run ``lane(*args, **static)``, preferring a prefetched executable.

    ``static`` holds jit static kwargs (baked into a prefetched executable's
    lowering; the tag encodes them).  A background compile still in flight
    for exactly this structure is joined rather than duplicated (it started
    earlier, so it finishes first; the worker signals the event in a
    ``finally``, so the wait always terminates).  A structural/placement
    mismatch, the executable's argument validation precedes execution, so
    ``args`` are intact, falls back to the ordinary jitted lane.

    ``notice = (emit, ns, label)`` extends the fixed-boundary
    ``compile_notice`` convention to the free lanes: the first call for a
    given structure in this process emits the one-line attribution BEFORE
    the compile (or before joining an in-flight background compile), so a
    file-redirected cluster log shows what a silent multi-minute pause is
    building.  The caller passes it only when verbose; the emit must flush
    (the CLI sink does).
    """
    kwargs = static or {}
    if jax.config.jax_disable_jit:
        return lane(*args, **kwargs)
    if notice is None and not _LANE_EXECUTABLES and not _FB_PREFETCH_ATTEMPTED:
        return lane(*args, **kwargs)
    key = _fb_lane_signature(tag, args)
    with _FB_LOCK:
        pending = _FB_INFLIGHT.get(key)
    if notice is not None and key not in _USED_LANE_KEYS:
        emit, ns, label = notice
        emit(compile_notice(
            int(ns), lane=str(label),
            prefetched=(pending is not None or key in _LANE_EXECUTABLES),
        ), end="")
    _USED_LANE_KEYS.add(key)
    if pending is not None:
        pending.wait()
    executable = _LANE_EXECUTABLES.get(key)
    if executable is not None:
        try:
            return executable(*args)
        except Exception as error:
            notice_compile_fallback(error)
    return lane(*args, **kwargs)


def _prefetch_stage_lane_set(
    inp: VmecInput, *, external_field: Any, ns: int, ftol: float | None,
    max_iterations: int | None, time_step: float | None, tcon0: float | None,
    gamma: float | None, nstep: int | None, lconm1: bool,
    precon_type: str | None, prec2d_threshold: float | None, prec2d: Any,
    use_fft: bool, device: Any, lmove_axis: bool | None,
    vacuum_on: bool | None, entry_lanes: bool, cancel: threading.Event,
) -> None:
    """AOT-compile one free-boundary stage's lane set (background worker).

    Builds runtime/carry templates exactly as ``_solve_free_boundary_stage``
    does (cheap structure assembly. No force evaluation) and compiles the
    lanes the stage will need: the entry lanes first (``entry_lanes`` is set
    by the cross-rung launch only, the within-stage launch skips them
    because the main thread is already compiling them), then the
    post-activation set ordered by the scheduling rationale on the job list
    below.  ``vacuum_on`` prunes the set when the stage's entry mode is
    known (``None`` compiles both).  Any failure leaves the affected lane
    to on-demand compilation.
    """
    resolution = free_boundary_resolution(inp, external_field, ns=int(ns))
    time_step0, _ = _loop_driver_config(inp, time_step=time_step, nstep=nstep)
    with device_context(device, resolution):
        rt = prepare_runtime(
            inp, resolution, ftol=ftol, max_iterations=max_iterations,
            tcon0=tcon0, gamma=gamma,
            lconm1=lconm1, precon_type=precon_type,
            prec2d_threshold=prec2d_threshold, prec2d=prec2d, use_fft=use_fft,
        )
        if lmove_axis is not None and bool(rt.lmove_axis) != bool(lmove_axis):
            rt = replace(rt, lmove_axis=bool(lmove_axis))
        state = _initial_state(rt.setup)
        axis_r0, axis_z0 = _vacuum_scalars(state, rt)[2:4]
        basis, fused, vacuum_lane = _vacuum_executables(
            resolution, mf=int(inp.mpol) + 1, nf=int(inp.ntor),
            signgs=int(rt.setup.signgs),
            wint=np.asarray(rt.trig.wint, dtype=float),
            modes=rt.modes, axis_r0=axis_r0, axis_z0=axis_z0, use_fft=use_fft,
        )
        ns_i = int(resolution.ns)
        dtype = rt.setup.s_full.dtype
        zeros_edge = jnp.zeros((basis.ntheta3, basis.nzeta), dtype=dtype)
        rt_fixed = replace(rt, lfreeb=False, release_m1_n0=True, bsqvac_edge=zeros_edge,
                           presf_ns_scale=jnp.asarray(0.0, dtype=dtype))
        rt_freeb = replace(
            rt, lfreeb=True, jmax=ns_i, bsqvac_edge=zeros_edge,
            presf_ns_scale=jnp.asarray(
                _presf_ns_scale(inp, ns_i), dtype=dtype),
        )
        carry_fixed = _initial_carry(
            state, rt_fixed, ijacob=0, time_step0=time_step0)
        carry_freeb = _initial_carry(
            state, rt_freeb, ijacob=0, time_step0=time_step0)
        out = jax.eval_shape(fused.full, state, rt_freeb, external_field)
        z = lambda sd: jnp.zeros(sd.shape, dtype=sd.dtype)  # noqa: E731
        int_dtype = carry_freeb.iteration.dtype
        vc = _VacuumLoopCarry(
            carry=carry_freeb,
            rcon0=rt_freeb.rcon0, zcon0=rt_freeb.zcon0,
            bsqvac=zeros_edge, rbsq=z(out["rbsq"]),
            mode_matrix=z(out["mode_matrix"]),
            mode_factor=z(out["mode_factor"]),
            mode_pivots=z(out["mode_pivots"]),
            bvec_nonsing=z(out["bvec_nonsing"]), potvac=z(out["potvac"]),
            surface_fields=tuple(z(s) for s in out["surface_fields"]),
            ivac=jnp.asarray(1, dtype=int_dtype),
            nvacskip=jnp.asarray(1, dtype=int_dtype),
            nvskip0=jnp.asarray(1, dtype=int_dtype),
            delbsq=jnp.asarray(1.0, dtype=dtype),
            delbsq_traj=jnp.full((_trajectory_rows(rt),), np.nan, dtype=dtype),
            ctor=jnp.asarray(0.0, dtype=dtype),
            rbtor=jnp.asarray(0.0, dtype=dtype),
            vacuum_calls=jnp.asarray(0, dtype=int_dtype),
            full_updates=jnp.asarray(0, dtype=int_dtype),
        )

        # Job order is first-use order for the entry lanes (the next rung
        # needs them the moment it starts), then LONGEST-FIRST for the
        # post-activation set: the steady vacuum loop is both the costliest
        # compile and the stage's critical path, and ``_call_lane`` joining
        # an in-flight compile means starting it as early as possible always
        # wins, while the cheaper fused-full/turn-on lanes compile on the
        # main thread in parallel exactly as they would without prefetch.
        fft = {"use_fft": use_fft}
        jobs: list[tuple[Any, Any, tuple, dict[str, Any]]] = []
        if entry_lanes and vacuum_on is not True:
            jobs += [
                (("fb_step", use_fft), _step_lane,
                 _step_args(carry_fixed, rt_fixed), fft),
            ]
        if entry_lanes and vacuum_on is not False:
            jobs.append(
                (("fb_step", use_fft), _step_lane,
                 _step_args(carry_freeb, rt_freeb), fft))
        jobs.append((("fb_vac", fused.cache_key), vacuum_lane,
                     (vc, rt_freeb, external_field), {}))
        if vacuum_on is not True:       # the turn-on pass shares the freeb step lane
            jobs.append((("fb_step", use_fft), _step_lane,
                         _step_args(carry_freeb, rt_freeb, state), fft))
        jobs.append((("fb_vacfull", fused.cache_key), fused.full,
                     (state, rt_freeb, external_field), {}))

        for tag, lane, args, static in jobs:
            if cancel.is_set():
                return
            key = _fb_lane_signature(tag, args)
            with _FB_LOCK:
                if (key in _LANE_EXECUTABLES or key in _USED_LANE_KEYS
                        or key in _FB_INFLIGHT):
                    continue
                done = threading.Event()
                _FB_INFLIGHT[key] = done
            try:
                _LANE_EXECUTABLES[key] = compile_lane(lane, *args, **static)
            finally:
                done.set()
                with _FB_LOCK:
                    _FB_INFLIGHT.pop(key, None)


def _launch_free_lane_prefetch(
    inp: VmecInput, *, external_field: Any, ns: int, ftol: float | None,
    max_iterations: int | None, time_step: float | None, tcon0: float | None,
    gamma: float | None, nstep: int | None, lconm1: bool,
    precon_type: str | None, prec2d_threshold: float | None, prec2d: Any,
    use_fft: bool, device: Any, lmove_axis: bool | None,
    vacuum_on: bool | None, entry_lanes: bool,
) -> tuple[threading.Thread, threading.Event] | None:
    """Start a stage lane-set prefetch thread; ``None`` when not applicable.

    Cache warming only (see the section comment): any failure inside the
    worker leaves every lane to on-demand compilation.  Returns the thread
    and its cancel event; setting the event stops the worker at the next
    lane boundary (an in-progress XLA compile cannot be interrupted).
    """
    if jax.config.jax_disable_jit:
        return None
    attempt_key = (
        int(ns), None if ftol is None else float(ftol),
        None if max_iterations is None else int(max_iterations),
        bool(use_fft), int(inp.mpol), int(inp.ntor), int(inp.nfp),
        bool(inp.lasym), bool(lconm1), time_step, tcon0, gamma, nstep,
        precon_type, prec2d_threshold, prec2d is None, str(device),
        lmove_axis, vacuum_on, bool(entry_lanes),
    )
    if attempt_key in _FB_PREFETCH_ATTEMPTED:
        return None
    _FB_PREFETCH_ATTEMPTED.add(attempt_key)
    cancel = threading.Event()

    def worker() -> None:
        try:
            _prefetch_stage_lane_set(
                inp, external_field=external_field, ns=ns, ftol=ftol,
                max_iterations=max_iterations, time_step=time_step,
                tcon0=tcon0, gamma=gamma, nstep=nstep, lconm1=lconm1,
                precon_type=precon_type, prec2d_threshold=prec2d_threshold,
                prec2d=prec2d, use_fft=use_fft, device=device,
                lmove_axis=lmove_axis, vacuum_on=vacuum_on,
                entry_lanes=entry_lanes, cancel=cancel,
            )
        except Exception as error:  # the stage compiles on demand when it starts
            notice_compile_fallback(error)

    thread = threading.Thread(
        target=worker, name="vmex-fb-lane-prefetch", daemon=True)
    thread.start()
    return thread, cancel


# ---------------------------------------------------------------------------
# Batched iteration lanes (NESTOR loop batching)
# ---------------------------------------------------------------------------
#
# The two lanes below keep the per-pass host driver's scaffolding on-device
# without touching the per-iteration numerics (same ops, same order):
#
# - :func:`_step_lane` (``until_activation``) runs every fixed-boundary iteration BEFORE
#   vacuum activation as one ``lax.while_loop``, exiting exactly where the
#   host driver would enter the funct3d.f IVAC0 block.
# - :func:`_make_vacuum_lane` runs the whole POST-turn-on steady state as one
#   ``lax.while_loop`` replaying the host pass verbatim in traced form: ivac
#   increment, 0.9 rcon0/zcon0 damping, the ivacskip/nvacskip cadence, the
#   full/skip fused NESTOR update, the ``bsqvac_edge`` runtime update, then
#   the shared ``_make_body`` iteration.  ``delbsq_traj`` records the
#   per-iteration DEL-BSQ diagnostic for verbose screen lines.
#
# Only the single turn-on pass (first vacuum call, ``In VACUUM`` block, soft
# restart, ``VACUUM PRESSURE TURNED ON`` banner) stays host-stepped: it
# mutates the carry/runtime once, between the two lanes.


@dataclass(frozen=True)
class _VacuumLoopCarry:
    """Traced carry of the steady-state free-boundary loop.

    Extends the solver ``_LoopCarry`` with the funct3d.f module state the
    host driver used to keep in :class:`FreeBoundaryState` / rebuilt
    runtimes: the damped ``rcon0/zcon0`` baselines, the NESTOR cache
    (``amatsav``/``bvecsav``), the vacuum cadence counters and the DEL-BSQ
    diagnostic (plus its per-iteration history for verbose printing).
    """

    carry: Any                  # solver._LoopCarry
    rcon0: Array; zcon0: Array
    bsqvac: Array               # NESTOR 0.5*|B|^2 on the boundary grid
    rbsq: Array                 # carried forces.f edge-pressure product
    mode_matrix: Array          # amatsav (scalpot.f)
    mode_factor: Array          # DGETRF factors of amatsav
    mode_pivots: Array
    bvec_nonsing: Array         # bvecsav (scalpot.f)
    potvac: Array
    surface_fields: tuple[Array, Array, Array, Array]
    ivac: Array; nvacskip: Array; nvskip0: Array
    delbsq: Array; delbsq_traj: Array
    ctor: Array; rbtor: Array
    vacuum_calls: Array; full_updates: Array


_register(_VacuumLoopCarry)


def _make_vacuum_lane(fused: FusedVacuum, *, use_fft: bool = False):
    """Build the jitted steady-state (post-turn-on) free-boundary loop.

    Closed over the per-basis :class:`FusedVacuum` (cached alongside it in
    ``_VACUUM_EXECUTABLE_CACHE``); ``rt``/``field``/carry enter as traced
    arguments, so one executable serves every solve at a given resolution.
    """

    def _pass(vc: _VacuumLoopCarry, rt: SolverRuntime, field) -> _VacuumLoopCarry:
        c = vc.carry
        it = c.iteration
        fsq_rz = c.fsqr + c.fsqz

        # funct3d.f computes geometry and its Jacobian ONCE per pass, before
        # bcovar/IVAC0, and the force build shares them.  Synthesize once
        # here: the Jacobian sign feeds the vacuum-source gate below and the
        # same synthesis is handed to the force evaluation at the end of the
        # pass (``evaluation_synthesis``), instead of inlining a second full
        # geometry synthesis into this traced lane (the old ``_jacobian_ok``
        # call).  Same ops on the same state — rows are bit-identical.
        coeffs, geometry = _geometry(c.state, rt, use_fft=use_fft)
        jacobian = half_mesh_jacobian(geometry, s=rt.setup.s_full)

        # NESTOR must never consume a sign-changed state (full funct3d.f/
        # evolve.f rationale: _jacobian_ok): feed it xstore and force a full
        # update whenever the current state is invalid.
        good = jnp.logical_not(jacobian.jacobian_sign_changed)
        vac_state = jax.tree.map(
            lambda a, b: jnp.where(good, a, b), c.state, c.xstore)

        # -- funct3d.f IVAC0 block (traced; same order as the host pass) ----
        ivac = vc.ivac + ((it > 1) & (fsq_rz <= ACTIVATION_FSQ)).astype(vc.ivac.dtype)
        rcon0 = 0.9 * vc.rcon0
        zcon0 = 0.9 * vc.zcon0
        one = jnp.ones((), dtype=vc.nvacskip.dtype)
        ivacskip = jnp.where(
            (ivac <= 2) | jnp.logical_not(good), jnp.zeros_like(vc.nvacskip),
            (it - c.iter1).astype(vc.nvacskip.dtype) % jnp.maximum(one, vc.nvacskip),
        )
        full = ivacskip == 0
        # int() truncation toward zero == astype for the positive operand.
        nvacskip = jnp.where(
            full,
            jnp.maximum(vc.nvskip0, (1.0 / jnp.maximum(1.0e-1, 1.0e11 * fsq_rz))
                        .astype(vc.nvacskip.dtype)),
            vc.nvacskip,
        )

        # -- vacuum.f update: full rebuild vs cached-matrix skip ------------
        rt_vac = replace(rt, rcon0=rcon0, zcon0=zcon0, bsqvac_edge=vc.bsqvac)

        def _full(_):
            out = fused.full(vac_state, rt_vac, field)
            return (out["bsqvac"], out["rbsq"], out["ctor"], out["rbtor"], out["potvac"],
                    out["surface_fields"],
                    out["delbsq_num"], out["delbsq_den"],
                    out["mode_matrix"], out["mode_factor"],
                    out["mode_pivots"], out["bvec_nonsing"])

        def _skip(_):
            out = fused.skip(vac_state, rt_vac, field, vc.bvec_nonsing,
                             vc.mode_factor, vc.mode_pivots)
            return (out["bsqvac"], out["rbsq"], out["ctor"], out["rbtor"], out["potvac"],
                    out["surface_fields"],
                    out["delbsq_num"], out["delbsq_den"],
                    vc.mode_matrix, vc.mode_factor,
                    vc.mode_pivots, vc.bvec_nonsing)

        (bsqvac, rbsq, ctor, rbtor, potvac, surface_fields,
         num, den, mode_matrix, mode_factor, mode_pivots,
         bvec_nonsing) = lax.cond(
             full, _full, _skip, None)

        delbsq = jnp.where(den != 0.0, num / den, vc.delbsq)
        idx = jnp.clip(it - 1, 0, rt.max_iterations - 1)
        delbsq_traj = lax.dynamic_update_slice_in_dim(
            vc.delbsq_traj, delbsq[None], idx, axis=0)

        # -- one eqsolve iteration with the refreshed edge field ------------
        # The force pass reuses the pass's single synthesis (funct3d.f
        # ordering: forces consume the geometry computed before IVAC0).
        new_carry = _make_body(
            replace(rt_vac, bsqvac_edge=bsqvac), use_fft=use_fft,
            evaluation_synthesis=(coeffs, geometry, jacobian),
        )(c)

        return _VacuumLoopCarry(
            carry=new_carry, rcon0=rcon0, zcon0=zcon0, bsqvac=bsqvac,
            rbsq=rbsq,
            mode_matrix=mode_matrix, mode_factor=mode_factor,
            mode_pivots=mode_pivots, bvec_nonsing=bvec_nonsing,
            potvac=potvac,
            surface_fields=surface_fields,
            ivac=ivac, nvacskip=nvacskip, nvskip0=vc.nvskip0,
            delbsq=delbsq, delbsq_traj=delbsq_traj, ctor=ctor, rbtor=rbtor,
            vacuum_calls=vc.vacuum_calls + 1,
            full_updates=vc.full_updates + full.astype(vc.full_updates.dtype),
        )

    def _lane(vc: _VacuumLoopCarry, rt: SolverRuntime, field) -> _VacuumLoopCarry:
        # A position-controlled field carries an iteration ``stop`` so the host
        # can update the control field; plain fields keep the unbounded loop.
        stop = getattr(field, "stop", None)

        def _running(v):
            live = jnp.logical_not(v.carry.done)
            return live if stop is None else live & (v.carry.iteration < stop)
        return lax.while_loop(_running, lambda v: _pass(v, rt, field), vc)

    return AotLane(_lane, identity=repr(fused.cache_key))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _solve_free_boundary_stage(
    inp: VmecInput,
    *,
    mgrid_path: str | Path | None = None,
    external_field: MgridField | None = None,
    resolution=None,
    ftol: float | None = None,
    max_iterations: int | None = None,
    verbose: bool = False,
    emit=emit_flushed,
    error_on_no_convergence: bool = True,
    initial_state: SpectralState | None = None,
    vacuum_continuation: FreeBoundaryState | None = None,
    time_step: float | None = None,
    tcon0: float | None = None,
    gamma: float | None = None,
    nstep: int | None = None,
    lconm1: bool = True,
    precon_type: str | None = None,
    prec2d_threshold: float | None = None,
    prec2d: Prec2DConfig | None = None,
    jacobian_retries: int = 2,
    constraint_continuation: tuple[Array, Array] | None = None,
    reuse_vacuum_cache: bool = False,
    allow_initial_axis_reguess: bool = True,
    use_fft: bool = False,
    emit_legend: bool = True,
    residual_continuation: (
        tuple[float | Array, float | Array, float | Array] | None
    ) = None,
    prefetch_compile: bool = False,
    prefetch_device: Any = None,
    position_control: PositionControl | None = None,
    position_control_state: PositionControlResult | None = None,
) -> _FreeBoundaryStageResult:
    """Internal single-grid free-boundary stage with multigrid continuation.

    ``external_field`` overrides the mgrid file (any
    :class:`~vmex.core.mgrid.MgridField`-compatible object with a
    ``b_cyl(r, phi, z)`` method, e.g. a direct-coil Biot-Savart field).
    Raises :class:`~vmex.core.errors.MgridNotFoundError` when the deck's
    mgrid file is missing and no field is supplied; the CLI stops with exit
    code 5 (VMEC2000 instead warns and runs the deck as fixed boundary).

    ``error_on_no_convergence=False`` returns the final state instead of
    raising when NITER is exhausted (useful against unconverged goldens).
    After VMEC2000's fatal 75-Jacobian-reset condition,
    ``jacobian_retries`` restarts the best finite plasma checkpoint with
    zero velocity and a halved/capped ``DELT``.  Vacuum/NESTOR structures are
    rebuilt for that checkpoint.  Set zero for the exact VMEC2000 stop.

    ``prefetch_compile=True`` overlaps this stage's post-entry lane
    compilation with its entry phase (see the free-boundary compile
    scheduling section above; results are bit-identical).
    ``prefetch_device`` is the multigrid driver's placement policy, consumed
    only by the prefetch worker.
    """
    if int(jacobian_retries) < 0:
        raise ValueError("jacobian_retries must be non-negative")
    if not bool(inp.lfreeb):
        raise ValueError("solve_free_boundary requires an LFREEB=T input")
    if external_field is None:
        external_field = _external_field_from_input(inp, mgrid_path)
    base_field = (external_field.base if isinstance(external_field, ControlledField)
                  else external_field)

    if resolution is None:
        resolution = free_boundary_resolution(inp, base_field)
    else:
        # A supplied resolution must still satisfy VMEC2000's angular
        # compatibility rule against a tabulated field — never let an
        # incompatible pairing reach iteration one (it produces NaN after
        # vacuum activation; VMEC2000 rejects it before solving).
        kp = _mgrid_planes(external_field)
        if (kp is not None and int(resolution.ntor) > 0
                and kp % int(resolution.nzeta) != 0):
            raise VmecInputError(
                f"solver NZETA = {int(resolution.nzeta)} does not divide "
                f"evenly into the mgrid table's {kp} toroidal planes per "
                "period (mgrid_mod.f ier=9)",
                hint="use free_boundary_resolution(), NZETA = 0, or a "
                     "divisor of the mgrid plane count",
            )
    # Host loop-driver scalars (initial DELT, NSTEP cadence): call-signature
    # config, never runtime pytree structure (solver._loop_driver_config).
    time_step0, nstep_cadence = _loop_driver_config(
        inp, time_step=time_step, nstep=nstep
    )
    rt = prepare_runtime(
        inp, resolution, ftol=ftol, max_iterations=max_iterations,
        tcon0=tcon0, gamma=gamma,
        lconm1=lconm1, precon_type=precon_type,
        prec2d_threshold=prec2d_threshold, prec2d=prec2d,
        use_fft=use_fft,
    )
    if not allow_initial_axis_reguess:
        rt = replace(rt, lmove_axis=False)
    ns = int(resolution.ns)
    dtype = rt.setup.s_full.dtype

    if initial_state is None:
        _init_state = _initial_state(rt.setup)
    else:
        expected = (ns, rt.modes.mnmax)
        if tuple(initial_state.R_cos.shape) != expected:
            raise ValueError(
                f"initial_state has shape {tuple(initial_state.R_cos.shape)}, "
                f"expected {expected}; interpolate with "
                "vmex.core.multigrid.interpolate_state first"
            )
        _init_state = initial_state
        # Unlike fixed boundary, do not replace the edge row: it is an evolved
        # unknown.  On a reset-style start (IVAC=-1), funct3d.f seeds the
        # constraint baseline from this state at iter2==iter1.  Across an
        # already-active radial transition, allocate_ns creates new zeroed
        # rcon0/zcon0 arrays and funct3d deliberately does not reseed them
        # (the seeding predicate requires IVAC<=0).
        if constraint_continuation is not None:
            rt = replace(
                rt, rcon0=jnp.asarray(constraint_continuation[0]),
                zcon0=jnp.asarray(constraint_continuation[1]))
        elif (vacuum_continuation is not None
              and vacuum_continuation.turned_on):
            rt = replace(
                rt, rcon0=jnp.zeros_like(rt.rcon0),
                zcon0=jnp.zeros_like(rt.zcon0))
        else:
            rt = runtime_with_baselines(rt, _init_state, use_fft=use_fft)
    ctl = None
    _initial_ijacob = 0
    # ``eqsolve.f`` retries a supplied axis when the first Jacobian changes
    # sign.  The fixed-boundary driver already did this in ``_solve_stage``;
    # free boundary must do it *before* constructing the fused axis-current
    # filament, otherwise a recoverable bad axis can fail the static-topology
    # guard before iteration 1.
    if (
        allow_initial_axis_reguess
        and not bool(_jacobian_ok(_init_state, rt))
        and ns >= 3
    ):
        if verbose:
            emit(" INITIAL JACOBIAN CHANGED SIGN!")
            emit(" TRYING TO IMPROVE INITIAL MAGNETIC AXIS GUESS")
        rt, _init_state, _axis = reguess_initial_axis(rt, _init_state)
        if verbose:
            emit(improved_axis_block(
                _axis[0], _axis[3],
                raxis_cs=_axis[1] if resolution.lasym else None,
                zaxis_cc=_axis[2] if resolution.lasym else None,
            ), end="")
        _initial_ijacob = 1
        if not bool(_jacobian_ok(_init_state, rt)):
            # Preserve the normal typed solver failure and its remedy hint;
            # do not let the later axis-filament topology guard obscure it.
            from .errors import BAD_JACOBIAN_FLAG, VmecJacobianError, WERROR_MESSAGES
            raise VmecJacobianError(
                WERROR_MESSAGES[BAD_JACOBIAN_FLAG],
                hint="decrease DELT or provide a better RAXIS_*/ZAXIS_* guess",
                ier_flag=BAD_JACOBIAN_FLAG, iteration=1,
                jacobian_resets=1, fsq=(1.0, 1.0, 1.0),
            )
    if position_control is not None:
        # Read the targets after the axis re-guess: a deck with a zero
        # RAXIS_CC/ZAXIS_CS guess has R_00 = 0 until ``reguess_initial_axis``
        # runs, which made the default target (the initial axis) zero.
        ctl = position_control_state
        if ctl is None:
            ctl = initial_control(position_control, _init_state, rt.modes)
        external_field = wrap_field(base_field, ctl)
    _axis_r0, _axis_z0 = _vacuum_scalars(_init_state, rt)[2:4]
    basis, fused_vac, vacuum_lane = _vacuum_executables(
        resolution, mf=int(inp.mpol) + 1, nf=int(inp.ntor),
        signgs=int(rt.setup.signgs), wint=np.asarray(rt.trig.wint, dtype=float),
        modes=rt.modes, axis_r0=_axis_r0, axis_z0=_axis_z0, use_fft=use_fft,
    )

    zeros_edge = jnp.zeros((basis.ntheta3, basis.nzeta), dtype=dtype)
    carried_edge = zeros_edge
    if (vacuum_continuation is not None
            and vacuum_continuation.turned_on):
        if vacuum_continuation.rbsq is not None:
            # rbsq is a persistent angular array in VMEC2000.  At iter2=1
            # funct3d skips IVAC0, so forces.f consumes the coarse-stage rbsq
            # verbatim.  Express that product as an equivalent bsqvac on the
            # new geometry for the shared force seam.
            r_edge = _carried_edge_radius_lane(_init_state, rt)
            pres_ns = _vacuum_scalars(_init_state, rt)[5]
            rbsq = jnp.asarray(vacuum_continuation.rbsq, dtype=dtype)
            carried_edge = jnp.where(
                r_edge != 0.0, rbsq * jnp.asarray(rt.setup.hs) / r_edge,
                jnp.zeros_like(r_edge),
            ) - pres_ns * jnp.asarray(_presf_ns_scale(inp, ns), dtype=dtype)
        elif vacuum_continuation.bsqvac is not None:
            carried_edge = jnp.asarray(vacuum_continuation.bsqvac, dtype=dtype)
        if tuple(carried_edge.shape) != tuple(zeros_edge.shape):
            raise ValueError(
                "carried vacuum-pressure grid has shape "
                f"{tuple(carried_edge.shape)}, expected {tuple(zeros_edge.shape)}"
            )
    rt_fixed = replace(rt, lfreeb=False, release_m1_n0=True, bsqvac_edge=zeros_edge,
                       presf_ns_scale=jnp.asarray(0.0, dtype=dtype))
    rt_freeb = replace(
        rt, lfreeb=True, jmax=ns, bsqvac_edge=carried_edge,
        presf_ns_scale=jnp.asarray(_presf_ns_scale(inp, ns), dtype=dtype),
    )

    if vacuum_continuation is None:
        fb = FreeBoundaryState(
            ivac=-1,
            nvacskip=max(1, int(inp.nvacskip)),
            nvskip0=max(1, int(inp.nvacskip)),
        )
    else:
        # runvmec.f does not reset IVAC or the adaptive NVACSKIP at an
        # initialize_radial.f transition.  Carry those scalar controls (and
        # DEL-BSQ for screen parity).  A changed radial grid discards the
        # dynamic NESTOR matrix/vector; an equal-grid rerun preserves them,
        # matching initialize_radial.f's early return.
        fb = FreeBoundaryState(
            ivac=int(vacuum_continuation.ivac),
            nvacskip=max(1, int(vacuum_continuation.nvacskip)),
            nvskip0=max(1, int(vacuum_continuation.nvskip0)),
            turned_on=bool(vacuum_continuation.turned_on),
            delbsq=float(vacuum_continuation.delbsq),
            bsqvac=vacuum_continuation.bsqvac,
            rbsq=vacuum_continuation.rbsq,
            ctor=float(vacuum_continuation.ctor),
            rbtor=float(vacuum_continuation.rbtor),
            mode_matrix=(vacuum_continuation.mode_matrix
                         if reuse_vacuum_cache else None),
            mode_factor=(vacuum_continuation.mode_factor
                         if reuse_vacuum_cache else None),
            mode_pivots=(vacuum_continuation.mode_pivots
                         if reuse_vacuum_cache else None),
            bvec_nonsing=(vacuum_continuation.bvec_nonsing
                          if reuse_vacuum_cache else None),
            potvac=(vacuum_continuation.potvac
                    if reuse_vacuum_cache else None),
            surface_fields=(vacuum_continuation.surface_fields
                            if reuse_vacuum_cache else None),
        )
    vacuum_active = fb.turned_on

    # Overlapped lane compilation (opt-in; see the compile-scheduling section
    # above): while the main thread compiles/runs this stage's entry lanes, a
    # background thread AOT-compiles the lanes activation will need.  The
    # thread is joined before every exit below — a mid-compile
    # ``jax.clear_caches()`` from the driver's ``release_stage_cache`` point
    # is the one interaction the overlap must never have.
    prefetch = None
    if prefetch_compile:
        prefetch = _launch_free_lane_prefetch(
            inp, external_field=external_field, ns=ns, ftol=float(rt.ftol),
            max_iterations=int(rt.max_iterations),
            time_step=time_step0, tcon0=float(rt.tcon0),
            gamma=float(rt.gamma), nstep=nstep_cadence, lconm1=lconm1,
            precon_type=precon_type, prec2d_threshold=prec2d_threshold,
            prec2d=prec2d, use_fft=use_fft, device=prefetch_device,
            lmove_axis=bool(rt.lmove_axis), vacuum_on=bool(vacuum_active),
            entry_lanes=False,
        )

    def _lane_notice(label: str):
        """Verbose ``compile_notice`` payload for the free lanes: every
        free-lane compile pause is attributed in the (flushed) log BEFORE
        the compile starts."""
        return (emit, ns, label) if verbose else None

    try:
        if verbose:
            emit(stage_banner(ns, resolution.mnmax, float(rt.ftol), int(rt.max_iterations)), end="")
            # runvmec.f prints the residual legend once per run; later radial
            # rungs of a ladder keep only the NS banner and the column header.
            if emit_legend:
                emit(FORCE_ITERATIONS_BANNER, end="")
            emit(screen_header(lasym=resolution.lasym, lfreeb=True), end="")

        # An already-active multigrid stage evaluates with the free-boundary edge
        # row on its first pass, so its zero cache must have jmax=ns (not ns-1).
        rt_initial = rt_freeb if vacuum_active else rt_fixed
        carry = _initial_carry(
            _init_state,
            rt_initial,
            ijacob=_initial_ijacob,
            time_step0=time_step0,
            residuals=residual_continuation,
        )
        printed: set[int] = set()
        emit_start = 1
        #: per-iteration DEL-BSQ recorded by the batched steady-state lane; rows
        #: not covered (pre-activation, turn-on pass) fall back to ``fb.delbsq``
        #: exactly as the per-pass driver printed them.
        delbsq_rows: dict[int, float] = {}

        def _emit_due(final: bool) -> None:
            # Resume-index scan + transfer gate (solver._emit_lines twin):
            # rows below ``emit_start`` are printed or permanently non-due,
            # and a pass with no due row in range transfers nothing.  A due
            # row whose slot is not yet written pins the resume index, so a
            # later pass prints it exactly as the full rescan did — with the
            # then-current DEL-BSQ fallback, as before.
            nonlocal emit_start
            if not verbose:
                return
            iteration, done = (int(v) for v in jax.device_get((carry.iteration, carry.done)))
            upto = iteration if done or final else iteration - 1
            if not _due_rows_pending(
                    emit_start, upto, nstep=nstep_cadence, final=final):
                return
            # Transfer, then slice: a device slice compiles one program per upto.
            trajectory = np.asarray(carry.trajectory)[: max(upto, 0)]
            advancing = True
            resume = max(1, emit_start)
            for it_p in range(resume, upto + 1):
                due = (it_p == 1) or (it_p % nstep_cadence == 0) or (final and it_p == upto)
                if not due or it_p in printed:
                    if advancing:
                        resume = it_p + 1
                    continue
                row = trajectory[it_p - 1]
                if int(row[0]) != it_p:
                    advancing = False
                    continue
                emit(screen_line(
                    it_p, float(row[1]), float(row[2]), float(row[3]),
                    float(row[7]), float(row[10]), float(row[9]),
                    z_axis=float(row[8]) if resolution.lasym else None,
                    del_bsq=delbsq_rows.get(it_p, float(fb.delbsq)),
                ), end="")
                printed.add(it_p)
                if advancing:
                    resume = it_p + 1
            if bool(carry.done) and not final:
                # A done carry keeps this ``upto`` for the terminating
                # _emit_due(final=True) call, where row ``upto`` becomes
                # unconditionally due — never resume past it.
                resume = min(resume, max(upto, 1))
            emit_start = resume

        # VMEC2000's LMOVE_AXIS path is triggered by the *first force pass*, not
        # only by a bad Jacobian.  Run that pass explicitly before entering the
        # batched pre-/post-vacuum lanes.  If the shared solver body returns the
        # internal irst=4 transfer, rebuild both the plasma profiles and the
        # axis-dependent NESTOR filament/executables, then repeat iteration 1
        # once with ijacob=1.  The discarded triggering pass is not printed.
        carry = _call_lane(("fb_step", use_fft), _step_lane,
                           _step_args(carry, rt_initial), {"use_fft": use_fft},
                           notice=_lane_notice("free-iteration"))
        if (allow_initial_axis_reguess
                and int(carry.ier) == AXIS_REGUESS_FLAG
                and int(carry.ijacob) == 0 and ns >= 3):
            if verbose:
                emit(" TRYING TO IMPROVE INITIAL MAGNETIC AXIS GUESS")
            rt, _init_state, _axis = reguess_initial_axis(rt, _init_state)
            if verbose:
                emit(improved_axis_block(
                    _axis[0], _axis[3],
                    raxis_cs=_axis[1] if resolution.lasym else None,
                    zaxis_cc=_axis[2] if resolution.lasym else None,
                ), end="")
            _initial_ijacob = 1

            _axis_r0, _axis_z0 = _vacuum_scalars(_init_state, rt)[2:4]
            basis, fused_vac, vacuum_lane = _vacuum_executables(
                resolution, mf=int(inp.mpol) + 1, nf=int(inp.ntor),
                signgs=int(rt.setup.signgs),
                wint=np.asarray(rt.trig.wint, dtype=float),
                modes=rt.modes, axis_r0=_axis_r0, axis_z0=_axis_z0,
                # The rebuild must keep the same synthesis kernel: dropping
                # this silently swapped an FFT-selected run onto the dense
                # vacuum lane for the rest of the stage.
                use_fft=use_fft,
            )
            zeros_edge = jnp.zeros(
                (basis.ntheta3, basis.nzeta), dtype=dtype)
            carried_edge = zeros_edge
            if (vacuum_continuation is not None
                    and vacuum_continuation.turned_on):
                if vacuum_continuation.rbsq is not None:
                    r_edge = _carried_edge_radius_lane(_init_state, rt)
                    pres_ns = _vacuum_scalars(_init_state, rt)[5]
                    rbsq = jnp.asarray(vacuum_continuation.rbsq, dtype=dtype)
                    carried_edge = jnp.where(
                        r_edge != 0.0,
                        rbsq * jnp.asarray(rt.setup.hs) / r_edge,
                        jnp.zeros_like(r_edge),
                    ) - pres_ns * jnp.asarray(
                        _presf_ns_scale(inp, ns), dtype=dtype)
                elif vacuum_continuation.bsqvac is not None:
                    carried_edge = jnp.asarray(
                        vacuum_continuation.bsqvac, dtype=dtype)
            rt_fixed = replace(
                rt, lfreeb=False, release_m1_n0=True, bsqvac_edge=zeros_edge,
                presf_ns_scale=jnp.asarray(0.0, dtype=dtype),
            )
            rt_freeb = replace(
                rt, lfreeb=True, jmax=ns, bsqvac_edge=carried_edge,
                presf_ns_scale=jnp.asarray(
                    _presf_ns_scale(inp, ns), dtype=dtype),
            )
            # The NESTOR matrix/vector were built for the discarded axis.
            fb.mode_matrix = None
            fb.mode_factor = None
            fb.mode_pivots = None
            fb.bvec_nonsing = None
            fb.potvac = None
            rt_initial = rt_freeb if vacuum_active else rt_fixed
            retry_xcdot = carry.xcdot
            carry = _initial_carry(
                _init_state, rt_initial, ijacob=_initial_ijacob,
                time_step0=time_step0,
                xcdot=retry_xcdot,
                residuals=(carry.fsqr, carry.fsqz, carry.fsql),
            )
            carry = _call_lane(("fb_step", use_fft), _step_lane,
                           _step_args(carry, rt_initial), {"use_fft": use_fft},
                               notice=_lane_notice("free-iteration"))
        _emit_due(final=False)

        # A hot restart may already satisfy the fixed-boundary tolerance on
        # its first pass.  Free-boundary convergence is not defined until the
        # vacuum field has been applied, so advance to the activation check
        # instead of accepting that fixed-boundary state as the final result.
        carry = _resume_for_vacuum(carry, fb.ivac)

        int_dtype = carry.iteration.dtype
        max_passes = int(rt.max_iterations) + 400
        for _ in range(max_passes):
            if bool(carry.done):
                break
            if fb.ivac == -1:
                # Every fixed-boundary iteration before vacuum activation
                # runs as ONE jitted while_loop; the lane exits precisely where
                # the per-pass driver would have entered the IVAC0 block below.
                carry = _call_lane(("fb_step", use_fft), _step_lane,
                                   _step_args(carry, rt_fixed, until_activation=True), {"use_fft": use_fft},
                                   notice=_lane_notice("pre-vacuum loop"))
                _emit_due(final=False)
                if bool(carry.done):
                    break
                # Activation is now due: fall through to the host-stepped
                # turn-on pass (first vacuum call, soft restart, banners).
            elif fb.turned_on and int(carry.iteration) == 1:
                # funct3d.f wraps the entire IVAC0 block in ``iter2 > 1``.  At a
                # new radial grid, iteration 1 therefore uses the coarse stage's
                # carried bsqvac once; iteration 2 performs the first full update
                # against freshly selected resolution-specific NESTOR programs.
                carry = _call_lane(("fb_step", use_fft), _step_lane,
                           _step_args(carry, rt_freeb), {"use_fft": use_fft},
                                   notice=_lane_notice("free-iteration"))
                _emit_due(final=False)
                continue
            elif (fb.turned_on and not fb.banner_pending
                  and fb.mode_matrix is not None
                  and fb.mode_factor is not None
                  and fb.mode_pivots is not None):
                # The whole post-turn-on steady state runs as ONE jitted
                # while_loop (vacuum cadence + damping + iteration, traced).
                zeros_sur = jnp.zeros_like(rt_freeb.bsqvac_edge)
                vc = _VacuumLoopCarry(
                    carry=carry,
                    rcon0=rt_freeb.rcon0, zcon0=rt_freeb.zcon0,
                    bsqvac=rt_freeb.bsqvac_edge,
                    rbsq=jnp.asarray(fb.rbsq, dtype=dtype),
                    mode_matrix=fb.mode_matrix, mode_factor=fb.mode_factor,
                    mode_pivots=fb.mode_pivots,
                    bvec_nonsing=fb.bvec_nonsing,
                    potvac=fb.potvac,
                    surface_fields=((zeros_sur,) * 4 if fb.surface_fields is None
                                    else fb.surface_fields),
                    ivac=jnp.asarray(fb.ivac, dtype=int_dtype),
                    nvacskip=jnp.asarray(fb.nvacskip, dtype=int_dtype),
                    nvskip0=jnp.asarray(fb.nvskip0, dtype=int_dtype),
                    delbsq=jnp.asarray(fb.delbsq, dtype=dtype),
                    delbsq_traj=jnp.full((_trajectory_rows(rt),), np.nan, dtype=dtype),
                    ctor=jnp.asarray(fb.ctor, dtype=dtype),
                    rbtor=jnp.asarray(fb.rbtor, dtype=dtype),
                    vacuum_calls=jnp.asarray(fb.vacuum_calls, dtype=int_dtype),
                    full_updates=jnp.asarray(fb.full_updates, dtype=int_dtype),
                )
                if ctl is not None:
                    external_field = wrap_field(
                        base_field, ctl,
                        int(carry.iteration) + int(position_control.interval))
                vc = _call_lane(("fb_vac", fused_vac.cache_key), vacuum_lane,
                                (vc, rt_freeb, external_field),
                                notice=_lane_notice("steady vacuum loop"))
                carry = vc.carry
                if ctl is not None and not bool(carry.done):
                    ctl = update_control(
                        position_control, ctl,
                        measure_position(carry.state, rt.modes, position_control),
                        int(carry.iteration), float(vc.ctor) / MU0,
                        float(carry.fsqr) + float(carry.fsqz))
                rt_freeb = replace(rt_freeb, rcon0=vc.rcon0, zcon0=vc.zcon0,
                                   bsqvac_edge=vc.bsqvac)
                fb.ivac = int(vc.ivac)
                fb.nvacskip = int(vc.nvacskip)
                fb.delbsq = float(vc.delbsq)
                fb.bsqvac = vc.bsqvac
                fb.rbsq = vc.rbsq
                fb.mode_matrix = vc.mode_matrix
                fb.mode_factor = vc.mode_factor
                fb.mode_pivots = vc.mode_pivots
                fb.bvec_nonsing = vc.bvec_nonsing
                fb.potvac = vc.potvac
                fb.surface_fields = vc.surface_fields
                fb.ctor = float(vc.ctor)
                fb.rbtor = float(vc.rbtor)
                fb.vacuum_calls = int(vc.vacuum_calls)
                fb.full_updates = int(vc.full_updates)
                if verbose:
                    traj_db = np.asarray(vc.delbsq_traj)
                    for i in np.flatnonzero(~np.isnan(traj_db)):
                        delbsq_rows[int(i) + 1] = float(traj_db[i])
                _emit_due(final=False)
                continue
            it = int(carry.iteration)
            iter1 = int(carry.iter1)
            fsq_rz = float(carry.fsqr) + float(carry.fsqz)

            # NESTOR never consumes a sign-changed state: the restored xstore is
            # the vacuum source and the update is forced full (_jacobian_ok).
            jacobian_good = bool(
                _jacobian_ok(carry.state, rt, use_fft=use_fft))
            vacuum_source = carry if jacobian_good else replace(
                carry, state=carry.xstore)

            # -- funct3d.f IVAC0 block (host) -----------------------------------
            if it > 1 and fsq_rz <= ACTIVATION_FSQ:
                fb.ivac += 1
            rt_use = rt_fixed
            turnon_evaluation_state = None
            if fb.ivac >= 0:
                # Damp the constraint baselines (funct3d: 0.9 per iteration).
                rt_fixed = replace(rt_fixed, rcon0=0.9 * rt_fixed.rcon0, zcon0=0.9 * rt_fixed.zcon0)
                rt_freeb = replace(rt_freeb, rcon0=0.9 * rt_freeb.rcon0, zcon0=0.9 * rt_freeb.zcon0)
                ivacskip = (it - iter1) % max(1, fb.nvacskip)
                if fb.ivac <= 2 or not jacobian_good:
                    ivacskip = 0
                if ivacskip == 0:
                    fb.nvacskip = max(fb.nvskip0, int(1.0 / max(1.0e-1, 1.0e11 * fsq_rz)))
                bsqvac = _vacuum_step(
                    carry=vacuum_source, rt=rt_freeb, fb=fb, basis=basis,
                    fused_vac=fused_vac, field=external_field,
                    ivacskip=ivacskip, emit=emit, verbose=verbose,
                )
                if fb.ivac >= 1 and not fb.turned_on:
                    # funct3d.f soft start (restart_iter, irst = 2) applied on
                    # the host: best state restored, velocity zeroed (delt is NOT
                    # reduced: funct3d.f passes a local copy ``delt0`` to restart_iter),
                    # iter1 = iter2, ijacob += 1.  funct3d.f has already computed
                    # geometry at the pre-restart state, so preserve it for this
                    # pass's force evaluation (the momentum base remains xstore).
                    fb.turned_on = True
                    fb.banner_pending = True
                    turnon_evaluation_state = vacuum_source.state
                    carry = replace(
                        carry,
                        state=carry.xstore,
                        xcdot=jax.tree.map(jnp.zeros_like, carry.xcdot),
                        ijacob=carry.ijacob + 1,
                        iter1=carry.iteration,
                        # The preconditioner cache changes shape with jmax = ns;
                        # iter1 = iteration forces an immediate ns4 refresh, so
                        # the zeroed cache is never consumed.
                        cache=_zero_cache(rt_freeb),
                    )
                if fb.ivac >= 1:
                    rt_freeb = replace(rt_freeb, bsqvac_edge=jnp.asarray(bsqvac, dtype=dtype))
                    rt_use = rt_freeb

            if turnon_evaluation_state is None:
                carry = _call_lane(("fb_step", use_fft), _step_lane,
                           _step_args(carry, rt_use), {"use_fft": use_fft},
                                   notice=_lane_notice("free-iteration"))
            else:
                carry = _call_lane(
                    ("fb_step", use_fft), _step_lane,
                    _step_args(carry, rt_use, turnon_evaluation_state),
                    {"use_fft": use_fft},
                    notice=_lane_notice("vacuum turn-on"))

            if fb.banner_pending:
                if verbose:
                    emit(vacuum_banner(it), end="")
                fb.banner_pending = False
                fb.ivac = max(fb.ivac, 2)  # eqsolve.f: ivac = ivac + 1 after banner
            _emit_due(final=False)

        _emit_due(final=True)
        ier = int(carry.ier)
        if ier == JAC75_FLAG and int(jacobian_retries) > 0:
            retry_step = min(0.5, 0.5 * time_step0)
            if verbose:
                emit(
                    " JACOBIAN RECOVERY RETRY: RESTARTING BEST FINITE "
                    f"STATE WITH DELT = {retry_step:.6g}"
                )
            # Retire this stage's prefetch before recursing: DELT is host
            # loop-driver config (not meta), so the retry's lane structures
            # match and any already-compiled executables are reused; the
            # recursed stage relaunches its own worker for the remainder
            # (the finally below re-joins harmlessly).
            if prefetch is not None:
                prefetch[1].set()
                prefetch[0].join()
            current_rt = rt_freeb if fb.turned_on else rt_fixed
            return _solve_free_boundary_stage(
                inp,
                mgrid_path=mgrid_path,
                external_field=external_field,
                resolution=resolution,
                ftol=ftol,
                max_iterations=max_iterations,
                verbose=verbose,
                emit=emit,
                error_on_no_convergence=error_on_no_convergence,
                initial_state=carry.xstore,
                vacuum_continuation=fb,
                time_step=retry_step,
                tcon0=tcon0,
                gamma=gamma,
                nstep=nstep,
                lconm1=lconm1,
                precon_type=precon_type,
                prec2d_threshold=prec2d_threshold,
                prec2d=prec2d,
                # The retry must keep the same synthesis kernel: dropping this
                # silently fell back to the dense transform exactly on the
                # high-mode recoveries where the FFT selection matters most.
                use_fft=use_fft,
                jacobian_retries=int(jacobian_retries) - 1,
                constraint_continuation=(
                    current_rt.rcon0, current_rt.zcon0
                ) if fb.turned_on else None,
                # NESTOR's matrix and axis-current filament depend on the
                # checkpoint geometry; never reuse the failed attempt's compiled
                # dynamic cache even at an equal radial resolution.
                reuse_vacuum_cache=False,
                allow_initial_axis_reguess=False,
                residual_continuation=(carry.fsqr, carry.fsqz, carry.fsql),
                prefetch_compile=prefetch_compile,
                prefetch_device=prefetch_device,
                position_control=position_control,
                position_control_state=ctl,
            )
        def _final_control(res):
            if ctl is None:
                return res
            now = measure_position(carry.state, rt.modes, position_control)
            return replace(res, position_control=replace(ctl, measured=now))

        _warn_outside_grid(carry.state, rt_freeb if fb.turned_on else rt_fixed, external_field)
        if ier == MORE_ITER_FLAG and not error_on_no_convergence:
            result = _result_from_carry(carry, rt_freeb if fb.turned_on else rt_fixed)
            return _FreeBoundaryStageResult(
                _final_control(replace(
                    result, converged=False, ier_flag=MORE_ITER_FLAG,
                    vacuum=_vacuum_output(fb, basis))), fb,
                carry.xstore, rt_freeb.rcon0 if fb.turned_on else rt_fixed.rcon0,
                rt_freeb.zcon0 if fb.turned_on else rt_fixed.zcon0)
        if ier == SUCCESSFUL_TERM_FLAG:
            return _FreeBoundaryStageResult(
                _final_control(replace(
                    _result_from_carry(
                        carry, rt_freeb if fb.turned_on else rt_fixed),
                    vacuum=_vacuum_output(fb, basis),
                )), fb,
                carry.xstore, rt_freeb.rcon0 if fb.turned_on else rt_fixed.rcon0,
                rt_freeb.zcon0 if fb.turned_on else rt_fixed.zcon0)
        return _FreeBoundaryStageResult(
            _final_control(replace(
                _finalize(carry, rt_freeb if fb.turned_on else rt_fixed),
                vacuum=_vacuum_output(fb, basis),
            )), fb,
            carry.xstore, rt_freeb.rcon0 if fb.turned_on else rt_fixed.rcon0,
            rt_freeb.zcon0 if fb.turned_on else rt_fixed.zcon0)
    finally:
        if prefetch is not None:
            prefetch[1].set()      # stop at the next lane boundary
            prefetch[0].join()




def solve_free_boundary(
    inp: VmecInput,
    *,
    mgrid_path: str | Path | None = None,
    external_field: MgridField | None = None,
    resolution=None,
    ftol: float | None = None,
    max_iterations: int | None = None,
    verbose: bool = False,
    emit=emit_flushed,
    error_on_no_convergence: bool = True,
    initial_state: SpectralState | None = None,
    device: Any = AUTO,
    time_step: float | None = None,
    tcon0: float | None = None,
    gamma: float | None = None,
    nstep: int | None = None,
    lconm1: bool = True,
    precon_type: str | None = None,
    prec2d_threshold: float | None = None,
    prec2d: Prec2DConfig | None = None,
    jacobian_retries: int = 2,
    use_fft: bool | None = None,
    position_control: PositionControl | bool | None = None,
    three_terms: Any = None,
) -> SolveResult:
    """Single-grid free-boundary solve (``eqsolve.f`` + ``funct3d.f`` IVAC0).

    ``initial_state`` hot-restarts at the same radial resolution.  Its entire
    plasma state, including the evolved edge, is preserved; use
    :func:`vmex.core.multigrid.interpolate_state` first when the resolution
    differs.  As in VMEC2000 reset-file starts, vacuum activation is repeated.

    ``device`` has the same explicit/default placement semantics as
    :func:`vmex.core.solver.solve`.  Use
    :func:`vmex.core.multigrid.solve_free_boundary_multigrid` for the complete
    ``NS_ARRAY`` ladder.  Time-step, constraint, print-cadence, m=1-constraint,
    optional 2D-preconditioner overrides, and bounded ``jacobian_retries``
    recovery mirror :func:`vmex.core.solver.solve`. The returned
    ``result.vacuum`` contains the final NESTOR potential modes and surface
    fields, without internal matrix caches.

    ``position_control`` (a :class:`~vmex.core.position_control.PositionControl`;
    ``None`` follows the deck's ``LPOSITION_CONTROL``, ``False`` forces it off) adds a feedback-controlled uniform vertical field to
    the external field so a current-carrying plasma stays at a target radius
    when the coil field is radially unstable; the converged correction is
    ``result.position_control``.

    ``three_terms`` (a :class:`~vmex.core.freeboundary_three_terms.ThreeTermsConfig`
    or ``True``; ``None`` follows the deck's ``LTHREE_TERMS``, ``False``
    forces it off) replaces NESTOR as in
    :func:`vmex.core.multigrid.solve_free_boundary_multigrid`, on this single
    grid.
    """
    from .freeboundary_three_terms import _on_ladder, resolve_three_terms
    three_terms = resolve_three_terms(three_terms, inp)
    if three_terms is not None:
        if initial_state is not None:
            raise NotImplementedError("three_terms starts from the deck boundary; set it on inp instead of "
                                      "passing initial_state")
        ns = int(np.ravel(inp.ns_array)[0]) if resolution is None else int(resolution.ns)
        return _on_ladder(
            inp, three_terms, ns_array=[ns],
            ftol_array=[float(np.ravel(inp.ftol_array)[0]) if ftol is None else float(ftol)],
            niter_array=[int(np.ravel(inp.niter_array)[0]) if max_iterations is None else int(max_iterations)],
            raise_unconverged=error_on_no_convergence, position_control=position_control,
            deck_only=dict(gamma=gamma, tcon0=tcon0), mgrid_path=mgrid_path, external_field=external_field,
            verbose=verbose, device=device)
    if resolution is None:
        if initial_state is None:
            warn_first_stage_only(inp, "solve_free_boundary", "solve_free_boundary_multigrid")
        # The angular grid depends on the field table (VMEC2000's NZETA
        # divisibility rule), so the field must be loaded before the
        # resolution is minted; a supplied resolution is validated against
        # the field inside the stage instead.
        if external_field is None:
            external_field = _external_field_from_input(inp, mgrid_path)
        resolution = free_boundary_resolution(inp, external_field)
    position_control = resolve_position_control(position_control, inp)
    target = _placement_device(device, resolution)
    external_field = _put_numeric_leaves(external_field, target)
    initial_state = _put_numeric_leaves(initial_state, target)
    with device_context(device, resolution):
        stage = _solve_free_boundary_stage(
            inp, mgrid_path=mgrid_path, external_field=external_field,
            resolution=resolution, ftol=ftol, max_iterations=max_iterations,
            verbose=verbose, emit=emit,
            error_on_no_convergence=error_on_no_convergence,
            initial_state=initial_state, vacuum_continuation=None,
            time_step=time_step, tcon0=tcon0, gamma=gamma, nstep=nstep,
            lconm1=lconm1,
            precon_type=precon_type, prec2d_threshold=prec2d_threshold,
            prec2d=prec2d,
            jacobian_retries=jacobian_retries,
            constraint_continuation=None, reuse_vacuum_cache=False,
            use_fft=_resolve_use_fft(use_fft, device, resolution),
            position_control=position_control,
        )
    return stage.result


def relax_free_boundary_constraint(
    inp: VmecInput,
    result: SolveResult,
    *,
    external_field: MgridField | None = None,
    mgrid_path: str | Path | None = None,
    iterations: int = 2000,
    tcon0: float = 1e-3,
    **solve_kwargs: Any,
) -> SolveResult:
    """Continue a converged free-boundary solve with a weak spectral constraint.

    The ``m (m - 1)``-filtered spectral-condensation force (``tcon``, ``bcovar.f``)
    has a normal part, so a converged free-boundary LCFS balances it as well as
    the vacuum pressure and is not exactly a flux surface of the coils; VMEC2000
    and VMEC++ share this.  This hot-restarts ``result.state`` at ``tcon0`` for
    ``iterations`` iterations and returns the lowest-``fsq`` iterate (the weak
    constraint has a slowly growing mode, so the final iterate can be far worse;
    the continuation is replayed to the minimum when it ends a decade above it).
    ``result.converged`` is then ``False``: judge the result by the field, not by
    ``ftol``.  Opt-in; it needs ``mpol`` and ``ntor`` that resolve the coils
    (docs/howto/free-boundary.md).  ``solve_kwargs`` go to :func:`solve_free_boundary`.
    """
    kwargs = dict(mgrid_path=mgrid_path, external_field=external_field,
                  initial_state=result.state, tcon0=float(tcon0),
                  error_on_no_convergence=False, **solve_kwargs)
    relaxed = solve_free_boundary(inp, max_iterations=int(iterations), **kwargs)
    history = np.asarray(relaxed.fsq_history, dtype=float)
    if relaxed.converged or history.ndim != 2 or len(history) == 0:
        return relaxed
    fsq = np.nan_to_num(history[:, :3].sum(axis=1), nan=np.inf)
    best = int(np.argmin(fsq)) + 1
    if not fsq[-1] > 10.0 * fsq[best - 1]:
        return relaxed
    # ``max_iterations`` is a data field, so the replay reuses the compiled lanes.
    return solve_free_boundary(inp, max_iterations=best, **{**kwargs, "verbose": False})


def _phiedge_metric(metric: Any):
    """Resolve ``metric`` to a host callable ``(inp, result) -> float``."""
    if callable(metric):
        return metric
    if metric not in ("r_outboard", "volume"):
        raise ValueError(f"metric must be 'r_outboard', 'volume' or a callable, got {metric!r}")
    from .wout import wout_from_result

    def evaluate(inp: VmecInput, result: SolveResult) -> float:
        wout = wout_from_result(inp, result)
        if metric == "volume":
            return float(wout.volume_p)
        return float(np.sum(np.asarray(wout.rmnc)[-1]))  # LCFS R at theta = phi = 0

    return evaluate


def solve_phiedge(
    inp: VmecInput,
    external_field: MgridField | None = None,
    target: float = 0.0,
    *,
    metric: Any = "r_outboard",
    phiedge0: float | None = None,
    rtol: float = 1e-4,
    max_iter: int = 12,
    **solve_kwargs: Any,
) -> tuple[VmecInput, SolveResult]:
    """Find the PHIEDGE whose free-boundary LCFS meets a geometric target.

    Each residual ``metric - target`` is one :func:`solve_free_boundary`
    call, warm-started from the nearest converged state.  The root is found
    by a host-side secant that switches to bisection once the target is
    bracketed; a step whose solve fails, or needs more than twice the first
    (cold) solve's iterations, is halved back toward the last converged
    PHIEDGE.  The first step is a 5% probe; the secant fixes its
    direction, so the metric need not grow with ``|PHIEDGE|``.  For the
    derivative of the solved PHIEDGE with respect to coil parameters, see
    :func:`vmex.core.freeboundary_implicit.phiedge_root`.

    Parameters
    ----------
    inp, external_field:
        The free-boundary deck and field, as for :func:`solve_free_boundary`.
    target:
        The value the metric must reach, in the metric's units.
    metric:
        ``"r_outboard"`` (LCFS major radius at ``theta = phi = 0`` [m], the
        outboard midplane of a stellarator-symmetric deck), ``"volume"``
        (plasma volume [m^3]) or a callable ``(inp, result) -> float``.
    phiedge0:
        Initial PHIEDGE [Wb]; defaults to ``inp.phiedge``.
    rtol:
        Stop when ``|metric - target| <= rtol * |target|``.
    max_iter:
        Maximum number of free-boundary solves.
    **solve_kwargs:
        Forwarded to :func:`solve_free_boundary` (``mgrid_path``, ``ftol``,
        ``max_iterations``, ...).

    Returns
    -------
    tuple[VmecInput, SolveResult]
        The deck with the solved ``phiedge`` and its converged solve result.

    Raises
    ------
    vmex.core.errors.VmecConvergenceError
        No PHIEDGE met the target within ``max_iter`` solves, for example
        because the target is out of reach or no equilibrium exists there.
    """
    if solve_kwargs.get("resolution") is None:  # said once for this call, not for each trial solve
        warn_first_stage_only(inp, "solve_phiedge", "solve_free_boundary_multigrid")
    from .freeboundary_three_terms import resolve_three_terms
    if resolve_three_terms(solve_kwargs.get("three_terms"), inp) is not None:
        raise NotImplementedError("solve_phiedge warm-starts NESTOR; pass three_terms=False or set LTHREE_TERMS = F")
    evaluate = _phiedge_metric(metric)
    x = float(inp.phiedge if phiedge0 is None else phiedge0)
    if x == 0.0:
        raise ValueError("the PHIEDGE guess must be nonzero")
    tol = rtol * max(abs(float(target)), 1e-300)
    good: list[tuple[float, float, SolveResult]] = []  # converged (phiedge, residual, result)
    last_failed = ""
    for _ in range(max_iter):
        trial = replace(inp, phiedge=x)
        kwargs = dict(solve_kwargs)
        warm = None
        if good:  # a warm start needing twice the cold solve's iterations is failing
            warm = min(good, key=lambda g: abs(g[0] - x))[2].state
            kwargs["max_iterations"] = min(2 * int(good[0][2].iterations), int(
                solve_kwargs.get("max_iterations") or inp.niter_array[0]))
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", r"solve_free_boundary\(\) solves the first", RuntimeWarning)
                result = solve_free_boundary(trial, external_field=external_field,
                                             initial_state=warm, **kwargs)
        except VmecError as exc:
            if not good:
                raise
            last_failed = f"; the solve at PHIEDGE={x:.6g} failed: {exc}"
            x = 0.5 * (x + good[-1][0])
            continue
        f = evaluate(trial, result) - float(target)
        if abs(f) <= tol:
            return trial, result
        good.append((x, f, result))
        below = [g for g in good if g[1] < 0.0]
        above = [g for g in good if g[1] > 0.0]
        if len(good) == 1:
            x_new = x * (1.05 if f < 0.0 else 0.95)  # metrics grow with |PHIEDGE|
        else:
            (x0, f0, _), (x1, f1, _) = good[-2], good[-1]
            x_new = x1 - f1 * (x1 - x0) / (f1 - f0) if f1 != f0 else 2.0 * x1
        if below and above:
            lo = min(below, key=lambda g: abs(g[1]))[0]
            hi = min(above, key=lambda g: abs(g[1]))[0]
            if not min(lo, hi) < x_new < max(lo, hi):
                x_new = 0.5 * (lo + hi)
        elif len(good) > 1:  # extrapolate at most twice the last step
            step = 2.0 * abs(good[-1][0] - good[-2][0])
            x_new = x + float(np.clip(x_new - x, -step, step))
        x = x_new
    name = metric if isinstance(metric, str) else getattr(metric, "__name__", "metric")
    raise VmecConvergenceError(
        f"PHIEDGE solve did not reach {name} = {target:.6g} in {max_iter} solves{last_failed}",
        hint="the target may be out of reach for this field; check it against a vacuum "
             "flux-surface plot or raise max_iter",
        iteration=max_iter)
