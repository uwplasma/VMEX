"""Run setup: radial grids, 1D flux/profile arrays, boundary processing, and
the initial interior guess. Everything a fixed-boundary solve needs before
the first iteration.

VMEC2000 counterparts
---------------------
- ``Sources/Initialization_Cleanup/profil1d.f``, radial grids (``hs``,
  ``sqrts``, ``shalf``, ``sm/sp``) and the 1D profiles ``phips/chips``,
  ``phipf/chipf``, ``iotas/iotaf``, ``icurv``, ``mass``, ``lamscale``:
  :func:`radial_grids`, :func:`flux_profiles`.
- ``Sources/Initialization_Cleanup/magnetic_fluxes.f``, ``torflux``/
  ``torflux_deriv`` from the ``APHI`` polynomial and ``polflux_deriv =
  piota(tf) * torflux_deriv``.
- ``Sources/Input_Output/readin.f``, boundary-coefficient processing: the
  ``lasym`` ``delta`` rotation, conversion to the internal ``rbcc/rbss/...``
  blocks, the Jacobian-sign check ``lflip = (rtest*ztest < 0)`` with
  ``signgs = -1``, and the ``lconm1`` m = 1 constraint:
  :func:`boundary_from_input`.
- ``Sources/Initialization_Cleanup/init_geometry.f90``, ``flip_theta``
  (``theta -> pi - theta`` sign factors ``(-1)**m``).
- ``Sources/Initialization_Cleanup/profil3d.f``, odd/even ``scalxc`` factors
  and the interior interpolation of boundary + axis into the volume:
  :func:`interior_guess`, :func:`run_setup`.
- ``Sources/Initialization_Cleanup/guess_axis.f``, the axis re-guess grid
  search used after a first bad-Jacobian start: :func:`guess_axis`.

Representation conventions (parity-critical)
--------------------------------------------
All spectral outputs are in the signed-(m, n) helical packing of
:func:`vmex.core.fourier.mode_table`, in VMEC *internal* normalization
(divided by ``mscale(m)*nscale(|n|)``) and, for the boundary and the initial
state, in the m = 1 *constrained* basis evolved by the solver
(``residue.f90`` / ``readin.f`` ``lconm1``).  Geometry synthesis
(:func:`vmex.core.geometry.real_space_geometry`) consumes the *physical*
basis; ``_geometry_state_arrays`` performs the conversion
(:func:`vmex.core.residuals.m1_constrained_to_physical` + the 3D lambda
axis closure).

Boundary/axis parsing and the ``guess_axis`` grid search are one-time host
NumPy code (data-dependent argmax); every produced array is a ``jnp`` array
and :func:`interior_guess` (the state-producing path) is jit-compatible.
Ported from the parity-proven legacy implementation
(``vmex.init_guess``, ``vmex.boundary``, ``vmex.energy``,
``vmex.solvers.fixed_boundary.profiles``); equivalence is enforced in
``tests/test_setup_ab.py``.
"""

from __future__ import annotations

import functools
import types
from dataclasses import dataclass
from typing import Any

import numpy as np

import jax
import jax.numpy as jnp

from . import profiles as prof
from .errors import VmecInputError
from .fourier import ModeTable, Resolution, TrigTables, mode_table, trig_tables
from .geometry import RealSpaceGeometry, apply_lambda_axis_closure, apply_lambda_cos_axis_closure, real_space_geometry
from .input import VmecInput
from .residuals import m1_constrained_to_physical, m1_physical_to_constrained
from .transforms import (
    odd_m_sqrt_s_scaling, physical_to_internal_scale,
    register_pytree_dataclass as _register,
)

__all__ = [
    "RadialGrids",
    "ProcessedBoundary",
    "RunSetup",
    "radial_grids",
    "boundary_from_input",
    "flux_profiles",
    "validate_torflux_monotone",
    "interior_guess",
    "guess_axis",
    "run_setup",
]

Array = Any

#: guess_axis.f ``limpts``: grid points per direction in the axis scan.
GUESS_AXIS_GRID_POINTS = 61


# ---------------------------------------------------------------------------
# Radial grids (profil1d.f)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RadialGrids:
    """VMEC radial full/half meshes (VMEC2000: ``profil1d.f``).

    With ``hs = 1/(ns-1)`` and 1-based Fortran index ``i``:

    - ``s_full(i) = hs*(i-1)``, full mesh, ``s in [0, 1]``;
    - ``s_half(i) = hs*|i-1.5|``, half mesh; the axis slot repeats the first
      interior value (``s_half(1) = s_half(2) = hs/2``, matching
      :func:`vmex.core.geometry.sqrt_s_half_mesh`);
    - ``sqrts = sqrt(s_full)`` with ``sqrts(ns) = 1`` exactly (round-off
      guard); ``shalf = sqrt(s_half)``;
    - ``sm(i) = shalf(i)/sqrts(i)``, ``sp(i) = shalf(i+1)/sqrts(i)`` with
      ``sm(1) = 0``, ``sp(1) = sm(2)`` and ``shalf(ns+1) = 1``, the odd-m
      half-mesh interpolation weights used by ``lamcal``/``precondn``;
    - ``hs``, the uniform radial step (0-d array).
    """

    s_full: Array
    s_half: Array
    sqrts: Array
    shalf: Array
    sm: Array
    sp: Array
    hs: Array


@dataclass(frozen=True)
class ProcessedBoundary:
    """Boundary coefficients after the ``readin.f`` processing chain.

    ``R_cos/R_sin/Z_cos/Z_sin`` are signed-(m, n) helical coefficients aligned
    with :func:`vmex.core.fourier.mode_table`, in internal normalization
    (divided by ``mscale*nscale``), theta-flipped when ``lflip`` and in the
    m = 1 constrained basis when ``lconm1`` (``readin.f``:
    ``rbss = (rbss + zbcs)/2`` etc.).  ``r00`` is the physical ``RBC(0, 0)``
    (VMEC ``r00 = rmn_bdy(0,0,rcc)``); ``signgs`` is always ``-1``
    (``readin.f``); ``lflip`` records the theta flip decision
    ``rtest*ztest < 0``.
    """

    R_cos: Array
    R_sin: Array
    Z_cos: Array
    Z_sin: Array
    r00: Array
    signgs: int
    lflip: bool


@dataclass(frozen=True)
class RunSetup:
    """Everything a fixed-boundary solve needs before iterating.

    Radial grids (``profil1d.f``; see :class:`RadialGrids` for definitions):
    ``s_full, s_half, sqrts, shalf, sm, sp, hs`` plus ``scalxc``, the odd-m
    ``1/sqrt(s)`` factors, shape ``(ns, mpol)`` (``profil3d.f``; equals
    :func:`vmex.core.transforms.odd_m_sqrt_s_scaling`).

    1D profiles (``profil1d.f``, half mesh unless noted; index 0 = axis slot
    is zeroed exactly as in Fortran): ``phips/chips/iotas/icurv/mass``, the
    full-mesh companions ``phipf/chipf/iotaf`` and ``lamscale``, formulas
    and flip/clamp conventions in :func:`flux_profiles`.  ``icurv`` is
    computed unconditionally; ``add_fluxes`` consumes it only when
    ``ncurr = 1``.
    ``psi_half`` and ``psi_edge`` are signed toroidal flux divided by
    ``2*pi`` at the half mesh and boundary.

    Boundary/axis: ``boundary_R_cos/...`` per :class:`ProcessedBoundary`;
    ``raxis_c/raxis_s/zaxis_c/zaxis_s`` are the *physical* axis coefficients
    actually used (input arrays, or the :func:`guess_axis` result when the
    input axis was all-zero and ``infer_axis_if_missing``).

    Initial state (``profil3d.f``): ``R_cos/R_sin/Z_cos/Z_sin`` shape
    ``(ns, mnmax)``, internal-normalized, m = 1-*constrained* spectral
    coefficients (the solver's evolution basis), and ``lambda_cos/
    lambda_sin`` (zero; ``profil1d.f`` zeroes the lambda block of ``xc``).
    ``_geometry_state_arrays`` gives the physical-basis inputs of
    :func:`vmex.core.geometry.real_space_geometry`.

    Static metadata: ``signgs`` (always -1), ``lflip``, ``lasym``, ``lthreed``,
    ``lconm1``, ``ncurr`` (0: prescribed iota, 1: prescribed current) and
    ``aphi``, the flux polynomial that places the surfaces.
    """

    # -- radial grids (profil1d.f / profil3d.f) --
    s_full: Array
    s_half: Array
    sqrts: Array
    shalf: Array
    sm: Array
    sp: Array
    hs: Array
    scalxc: Array

    # -- 1D profiles (profil1d.f) --
    phips: Array
    chips: Array
    iotas: Array
    icurv: Array
    mass: Array
    psi_half: Array
    psi_edge: Array
    phipf: Array
    chipf: Array
    iotaf: Array
    lamscale: Array

    # -- boundary (readin.f) and axis --
    boundary_R_cos: Array
    boundary_R_sin: Array
    boundary_Z_cos: Array
    boundary_Z_sin: Array
    raxis_c: Array
    raxis_s: Array
    zaxis_c: Array
    zaxis_s: Array

    # -- initial spectral state (profil3d.f), m=1-constrained internal --
    R_cos: Array
    R_sin: Array
    Z_cos: Array
    Z_sin: Array
    lambda_cos: Array
    lambda_sin: Array

    # -- static metadata --
    signgs: int
    lflip: bool
    lasym: bool
    lthreed: bool
    lconm1: bool
    ncurr: int
    aphi: tuple[float, ...]


_register(RadialGrids)
_register(ProcessedBoundary, meta=("signgs", "lflip"))
_register(RunSetup, meta=("signgs", "lflip", "lasym", "lthreed", "lconm1", "ncurr", "aphi"))


def radial_grids(ns: int, *, dtype=jnp.float64) -> RadialGrids:
    """Build the VMEC radial meshes (VMEC2000: ``profil1d.f``).

    Mesh definitions and axis/edge conventions: see :class:`RadialGrids`.
    """
    ns = int(ns)
    if ns < 2:
        one = jnp.ones((max(ns, 1),), dtype=dtype)
        zero = jnp.zeros_like(one)
        return RadialGrids(s_full=zero, s_half=zero, sqrts=one, shalf=one,
                           sm=zero, sp=one, hs=jnp.asarray(1.0, dtype=dtype))
    s_full = jnp.linspace(0.0, 1.0, ns, dtype=dtype)
    hs = s_full[1] - s_full[0]
    idx = jnp.arange(ns, dtype=dtype)
    s_half = hs * jnp.abs(idx - 0.5)
    sqrts = jnp.sqrt(s_full).at[-1].set(jnp.asarray(1.0, dtype=dtype))
    shalf = jnp.sqrt(s_half)
    # profil1d.f: sm(i) = shalf(i)/sqrts(i); sp(i) = shalf(i+1)/sqrts(i) with
    # shalf(ns+1) = 1; sm(1) = 0 and sp(1) = sm(2) (axis conventions).
    shalf_up = jnp.concatenate([shalf[1:], jnp.ones((1,), dtype=dtype)])
    sqrts_safe = jnp.where(sqrts > 0.0, sqrts, 1.0)
    sm = jnp.where(idx > 0, shalf / sqrts_safe, 0.0)
    sp = shalf_up / sqrts_safe
    sp = sp.at[0].set(sm[1])
    return RadialGrids(s_full=s_full, s_half=s_half, sqrts=sqrts, shalf=shalf,
                       sm=sm, sp=sp, hs=hs)


# ---------------------------------------------------------------------------
# Boundary processing (readin.f + init_geometry.f90 flip_theta)
# ---------------------------------------------------------------------------


def _volume_cubic(rbc, rbs, zbc, zbs, inp: VmecInput):
    """``(A, B)`` with ``V(c) = A c^2 + B c^3`` the volume when the ``m > 0``
    harmonics are scaled by ``c``.  ``V = 2 pi^2 <R^2 dZ/dtheta>`` is exact on
    the ``(3 mpol, 3 ntor)`` grid used here, and ``<R_0^2 dZ/dtheta> = 0``.
    """
    mpol, ntor, nfp = int(inp.mpol), int(inp.ntor), int(inp.nfp)
    theta = 2.0 * np.pi * np.arange(3 * mpol + 2) / (3 * mpol + 2)
    zeta = 2.0 * np.pi * np.arange(3 * ntor + 1) / ((3 * ntor + 1) * nfp)
    m = np.arange(mpol)
    angle = m * theta[:, None, None, None] - (np.arange(-ntor, ntor + 1)[:, None] * nfp
                                             * zeta[:, None, None])
    cos, sin = np.cos(angle), np.sin(angle)
    r0 = jnp.sum((m == 0) * (rbc * cos + rbs * sin), axis=(-2, -1))
    r1 = jnp.sum((m > 0) * (rbc * cos + rbs * sin), axis=(-2, -1))
    z1 = jnp.sum(m * (zbs * cos - zbc * sin), axis=(-2, -1))
    return (4.0 * np.pi**2 * jnp.mean(r0 * r1 * z1),
            2.0 * np.pi**2 * jnp.mean(r1**2 * z1))


def boundary_volume(inp: VmecInput) -> float:
    """Volume [m^3] enclosed by the input boundary, without solving."""
    return abs(float(sum(_volume_cubic(inp.rbc, inp.rbs, inp.zbc, inp.zbs, inp))))


def rescale_boundary_volume(rbc, rbs, zbc, zbs, inp: VmecInput):
    """``TVOLUME``/``LVOLUME_RFIX``: scale the boundary to enclose ``tvolume``.

    Without ``lvolume_rfix`` every harmonic is scaled by
    ``(tvolume/V)^(1/3)``.  With it the ``m = 0`` harmonics (axis shape and
    major radius) are held and the ``m > 0`` harmonics are scaled by ``c``,
    with ``V(c) = A c^2 + B c^3`` solved exactly by Newton's method, where
    VMEC2000 uses the Pappus estimate ``c = sqrt(tvolume/V)``.  Like VMEC2000,
    it does nothing for a free-boundary run (``lfreeb``).  Traceable:
    the scale factor carries the derivative of the volume constraint.

    An optimizer's raw boundary coefficients therefore hold a null direction:
    the overall scale of what gets rescaled (the ``m > 0`` harmonics with
    ``lvolume_rfix``, every harmonic otherwise) does not change the solved
    boundary.  Trust-region least squares tolerates it; hold one such
    coefficient fixed for a nonsingular Jacobian (a fixed ``RBC(0,0)`` already
    does so without ``lvolume_rfix``).
    """
    if inp.tvolume <= 0.0 or inp.lfreeb:  # VMEC2000 skips free boundary: the coils fix the size
        return rbc, rbs, zbc, zbs
    rbc, rbs, zbc, zbs = (jnp.asarray(x, dtype=float) for x in (rbc, rbs, zbc, zbs))
    a, b = _volume_cubic(rbc, rbs, zbc, zbs, inp)
    if not isinstance(a + b, jax.core.Tracer) and float(a + b) == 0.0:
        raise ValueError("TVOLUME: the boundary encloses zero volume, so it cannot be scaled")
    target = float(inp.tvolume) * jnp.sign(a + b)
    if not inp.lvolume_rfix:
        scale = jnp.cbrt(target / (a + b))
        return rbc * scale, rbs * scale, zbc * scale, zbs * scale
    c = jnp.sqrt(target / (a + b))
    for _ in range(10):
        c = c - (a * c**2 + b * c**3 - target) / (2.0 * a * c + 3.0 * b * c**2)
    if not isinstance(c, jax.core.Tracer) and not (
            np.isfinite(float(c)) and float(c) > 0.0
            and abs(float(a * c**2 + b * c**3 - target)) <= 1e-9 * abs(float(target))):
        raise ValueError(
            "LVOLUME_RFIX: no positive scale of the m > 0 harmonics encloses TVOLUME "
            f"= {float(inp.tvolume)} m^3 (the Newton iteration did not converge)")
    scale = jnp.where(np.arange(int(inp.mpol)) > 0, c, 1.0)
    return rbc * scale, rbs * scale, zbc * scale, zbs * scale


def _lasym_delta_rotation(rbc, rbs, zbc, zbs, *, mpol: int, ntor: int):
    """``readin.f`` lasym normalization: rotate theta so ``RBS(0,1) = ZBC(0,1)``.

    ``delta = atan2(rbs(0,1) - zbc(0,1), rbc(0,1) + zbs(0,1))`` (VMEC2000
    readin.f since 2021; the earlier ``atan`` over ``|rbc| + |zbs|`` misses
    the alignment when ``rbc(0,1)`` and ``zbs(0,1)`` differ in sign); every
    (n, m) pair is rotated by ``m*delta`` (cos/sin mixing).
    """
    if mpol < 2:
        return rbc, rbs, zbc, zbs
    delta = float(np.arctan2(rbs[ntor, 1] - zbc[ntor, 1], rbc[ntor, 1] + zbs[ntor, 1]))
    if delta == 0.0:
        return rbc, rbs, zbc, zbs
    m = np.arange(mpol, dtype=float)[None, :]
    cos_md, sin_md = np.cos(m * delta), np.sin(m * delta)
    rbc_new = rbc * cos_md + rbs * sin_md
    rbs_new = rbs * cos_md - rbc * sin_md
    zbc_new = zbc * cos_md + zbs * sin_md
    zbs_new = zbs * cos_md - zbc * sin_md
    return rbc_new, rbs_new, zbc_new, zbs_new


def _internal_blocks_from_input(inp: VmecInput) -> tuple[dict[str, np.ndarray], bool]:
    """``readin.f``: dense INDATA arrays -> internal ``rbcc/rbss/...`` blocks.

    Implements, in order: the lasym ``delta`` rotation, the accumulation

        ``rbcc(|n|,m) += rbc(n,m)``;  ``zbsc(|n|,m) += zbs(n,m)`` (m>0);
        3D: ``rbss(|n|,m) += sgn(n)*rbc`` (m>0), ``zbcs(|n|,m) -= sgn(n)*zbs``;
        lasym: ``rbsc += rbs`` (m>0), ``zbcc += zbc`` and (3D)
        ``rbcs -= sgn(n)*rbs``, ``zbss += sgn(n)*zbc`` (m>0)

    (with the free-boundary ``mfilter_fbdy/nfilter_fbdy`` skips), the theta
    flip when ``rtest*ztest < 0`` (``flip_theta``: sign ``(-1)**m`` factors,
    ``init_geometry.f90``), and the ``lconm1`` m = 1 constraint.  Returns the
    block dict and ``lflip``.
    """
    mpol, ntor = int(inp.mpol), int(inp.ntor)
    lthreed, lasym = ntor > 0, bool(inp.lasym)
    rbc = np.asarray(inp.rbc, dtype=float).copy()
    rbs = np.asarray(inp.rbs, dtype=float).copy()
    zbc = np.asarray(inp.zbc, dtype=float).copy()
    zbs = np.asarray(inp.zbs, dtype=float).copy()
    rbc, rbs, zbc, zbs = (np.array(a) for a in
                          rescale_boundary_volume(rbc, rbs, zbc, zbs, inp))
    if lasym:
        rbc, rbs, zbc, zbs = _lasym_delta_rotation(rbc, rbs, zbc, zbs,
                                                   mpol=mpol, ntor=ntor)

    shape = (ntor + 1, mpol)
    blocks = {name: np.zeros(shape) for name in
              ("rbcc", "rbss", "rbcs", "rbsc", "zbcc", "zbss", "zbcs", "zbsc")}
    for m in range(mpol):
        if inp.lfreeb and 1 < inp.mfilter_fbdy < m:
            continue
        for n in range(-ntor, ntor + 1):
            if inp.lfreeb and 0 < inp.nfilter_fbdy < abs(n):
                continue
            ni, isgn = abs(n), (0 if n == 0 else (1 if n > 0 else -1))
            j = n + ntor
            blocks["rbcc"][ni, m] += rbc[j, m]
            if m > 0:
                blocks["zbsc"][ni, m] += zbs[j, m]
            if lthreed:
                if m > 0:
                    blocks["rbss"][ni, m] += isgn * rbc[j, m]
                blocks["zbcs"][ni, m] -= isgn * zbs[j, m]
            if lasym:
                if m > 0:
                    blocks["rbsc"][ni, m] += rbs[j, m]
                blocks["zbcc"][ni, m] += zbc[j, m]
                if lthreed:
                    blocks["rbcs"][ni, m] -= isgn * rbs[j, m]
                    if m > 0:
                        blocks["zbss"][ni, m] += isgn * zbc[j, m]

    # readin.f: rtest/ztest Jacobian-sign check on the m=1 row; signgs = -1.
    lflip = False
    if mpol > 1:
        rtest = float(np.sum(blocks["rbcc"][:, 1]))
        ztest = float(np.sum(blocks["zbsc"][:, 1]))
        lflip = (rtest * ztest) < 0.0
    if lflip:
        # flip_theta (init_geometry.f90): theta -> pi - theta.
        signs = (-1.0) ** np.arange(mpol, dtype=float)[None, :]  # (-1)**m
        for name, fac in (("rbcc", 1), ("zbsc", -1), ("rbss", -1), ("zbcs", 1),
                          ("rbsc", -1), ("zbcc", 1), ("rbcs", 1), ("zbss", -1)):
            blocks[name][:, 1:] = (fac * signs * blocks[name])[:, 1:]
    return blocks, lflip


def _helical_from_internal_blocks(blocks: dict[str, np.ndarray], modes: ModeTable):
    """Internal ``rbcc/...`` blocks -> signed-(m, n) helical coefficients.

    Inverse of the ``readin.f`` accumulation on the ``mode_table`` packing
    (legacy ``vmex.boundary._boundary_helical_from_internal``): ``n = 0``
    rows map directly; for ``n != 0``, ``cos(mu)cos(nv)`` etc. combine as
    ``R_cos(m, +/-n) = (rbcc +/- rbss)/2`` and the m = 0 modes (stored only
    for ``n >= 0``) carry the whole ``rbcc/zbcs`` content.
    """
    m_arr = np.asarray(modes.m, dtype=int)
    n_arr = np.asarray(modes.n, dtype=int)
    K = m_arr.size
    out = {key: np.zeros((K,)) for key in ("R_cos", "R_sin", "Z_cos", "Z_sin")}
    b = blocks
    for k, (m, n) in enumerate(zip(m_arr, n_arr)):
        ni = abs(n)
        if m == 0 and n != 0:
            isgn = 1 if n > 0 else -1
            out["R_cos"][k] = b["rbcc"][ni, m]
            out["R_sin"][k] = -isgn * b["rbcs"][ni, m]
            out["Z_cos"][k] = b["zbcc"][ni, m]
            out["Z_sin"][k] = -isgn * b["zbcs"][ni, m]
        elif n == 0:
            out["R_cos"][k] = b["rbcc"][ni, m]
            out["R_sin"][k] = b["rbsc"][ni, m]
            out["Z_cos"][k] = b["zbcc"][ni, m]
            out["Z_sin"][k] = b["zbsc"][ni, m]
        elif n > 0:
            out["R_cos"][k] = 0.5 * (b["rbcc"][ni, m] + b["rbss"][ni, m])
            out["R_sin"][k] = 0.5 * (b["rbsc"][ni, m] - b["rbcs"][ni, m])
            out["Z_cos"][k] = 0.5 * (b["zbcc"][ni, m] + b["zbss"][ni, m])
            out["Z_sin"][k] = 0.5 * (b["zbsc"][ni, m] - b["zbcs"][ni, m])
        else:
            out["R_cos"][k] = 0.5 * (b["rbcc"][ni, m] - b["rbss"][ni, m])
            out["R_sin"][k] = 0.5 * (b["rbsc"][ni, m] + b["rbcs"][ni, m])
            out["Z_cos"][k] = 0.5 * (b["zbcc"][ni, m] - b["zbss"][ni, m])
            out["Z_sin"][k] = 0.5 * (b["zbsc"][ni, m] + b["zbcs"][ni, m])
    return out


def boundary_from_input(
    inp: VmecInput,
    *,
    modes: ModeTable,
    trig: TrigTables,
    lconm1: bool = True,
) -> ProcessedBoundary:
    """Process INDATA boundary coefficients into the solver representation.

    VMEC2000: ``readin.f``, lasym ``delta`` rotation, internal-block
    accumulation, theta flip / ``signgs = -1`` determination, the ``lconm1``
    m = 1 constraint, and the ``mscale*nscale`` internal normalization
    applied by ``profil3d.f`` (``t1 = 1/(mscale(m)*nscale(n))``).

    Host NumPy (one-time parsing); all outputs are ``jnp`` arrays.
    """
    scaled, r00, lflip = _boundary_host_arrays(inp, modes=modes, trig=trig)
    R_cos, R_sin, Z_cos, Z_sin = _boundary_m1_constrain(
        *scaled, modes=modes, lthreed=int(inp.ntor) > 0,
        lasym=bool(inp.lasym), lconm1=bool(lconm1),
    )
    return ProcessedBoundary(
        R_cos=R_cos, R_sin=R_sin, Z_cos=Z_cos, Z_sin=Z_sin,
        r00=jnp.asarray(r00), signgs=-1, lflip=lflip,
    )


def _boundary_host_arrays(
    inp: VmecInput, *, modes: ModeTable, trig: TrigTables
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float, bool]:
    """Host-NumPy head of :func:`boundary_from_input` (``readin.f`` parsing).

    Returns the internally scaled, *unconstrained* signed-(m, n) blocks
    ``(R_cos, R_sin, Z_cos, Z_sin)`` as NumPy arrays, the physical
    ``r00 = RBC(0, 0)`` and the theta-flip decision.  Split out so
    :func:`run_setup` can feed the array tail into one jitted lane instead of
    dispatching its ops one at a time (see :func:`_setup_lane`).
    """
    blocks, lflip = _internal_blocks_from_input(inp)
    r00 = float(blocks["rbcc"][0, 0])
    helical = _helical_from_internal_blocks(blocks, modes)
    scale = physical_to_internal_scale(modes, trig)
    return (
        (helical["R_cos"] * scale, helical["R_sin"] * scale,
         helical["Z_cos"] * scale, helical["Z_sin"] * scale),
        r00, bool(lflip),
    )


def _boundary_m1_constrain(
    R_cos: Array, R_sin: Array, Z_cos: Array, Z_sin: Array, *,
    modes: ModeTable, lthreed: bool, lasym: bool, lconm1: bool,
) -> tuple[Array, Array, Array, Array]:
    """``readin.f`` lconm1 conversion of one boundary row (traceable).

    The same rotation as ``residue.f90``; the m = 1 modes share one
    ``mscale*nscale`` factor, so it commutes with the internal scaling
    applied by :func:`_boundary_host_arrays`.
    """
    R_cos2, Z_sin2, R_sin2, Z_cos2 = m1_physical_to_constrained(
        jnp.asarray(R_cos)[None, :], jnp.asarray(Z_sin)[None, :],
        jnp.asarray(R_sin)[None, :], jnp.asarray(Z_cos)[None, :],
        modes=modes, lthreed=bool(lthreed), lasym=bool(lasym),
        lconm1=bool(lconm1),
    )
    return R_cos2[0], R_sin2[0], Z_cos2[0], Z_sin2[0]


# ---------------------------------------------------------------------------
# 1D flux and profile arrays (profil1d.f, magnetic_fluxes.f)
# ---------------------------------------------------------------------------


def _torflux_sign_reversal(aphi: np.ndarray) -> tuple[float, float] | None:
    """First interval of ``s`` in ``[0, 1]`` where ``Phi'(s)`` reverses sign.

    ``Phi'(s) = sum_i i*aphi(i)*s**(i-1)`` (``magnetic_fluxes.f``
    ``torflux_deriv``).  The radial coordinate ``s`` must be a flux label:
    ``Phi`` strictly one-signed-monotonic on the plasma volume, so ``Phi'``
    may touch zero (tangential extremum, boundary zeros at ``s = 0``/``1``)
    but must never change sign inside ``[0, 1]``.  Returns ``None`` when the
    map is valid (including the identically-zero derivative. That is the
    separate zero-effective-flux diagnosis), otherwise ``(lo, hi)``: the
    first run of intervals with sign opposite to the last reliably
    signed interval. Repeated roots may split under rounding, so ignore
    midpoint signs within the evaluation error of the polynomial. A reversal
    is missed if all its sampled values fall within that rounding bound.
    """
    aphi = np.asarray(aphi, dtype=float).ravel()
    if aphi.size == 0:
        return None
    dcoef = aphi * np.arange(1, aphi.size + 1, dtype=float)  # Phi' ordering: low->high
    if not np.any(dcoef):
        return None
    # np.roots wants highest-degree-first with a nonzero leading coefficient.
    trimmed = np.trim_zeros(dcoef[::-1], "f")
    if trimmed.size <= 1:
        return None  # constant Phi' never changes sign
    # Repeated roots can split into complex pairs. Keep their real parts
    # as breakpoints so a tangency cannot hide a wider reversal at its midpoint.
    roots = np.roots(trimmed).real
    interior = np.unique(roots[(roots > 1e-12) & (roots < 1.0 - 1e-12)])
    if interior.size == 0:
        return None
    # Evaluate Phi' at midpoints of the breakpoint partition {0, roots, 1}:
    # even-multiplicity roots keep the same sign on both sides.
    breakpoints = np.concatenate(([0.0], interior, [1.0]))
    mids = 0.5 * (breakpoints[:-1] + breakpoints[1:])
    values = np.polyval(trimmed, mids)
    # Horner uses at most 38 rounded operations for the degree-19 derivative.
    # Scale the error with the absolute polynomial to allow for cancellation.
    bound = 64 * np.finfo(float).eps * np.polyval(np.abs(trimmed), mids)
    reliable = np.flatnonzero(np.abs(values) > bound)
    if reliable.size < 2:
        return None
    signs = np.signbit(values[reliable])
    opposite = signs != signs[-1]
    if not opposite.any():
        return None
    start = int(np.argmax(opposite))
    stop = start + int(np.argmin(opposite[start:]))
    first, last = reliable[start], reliable[stop - 1]
    return float(breakpoints[first]), float(breakpoints[last + 1])


def validate_torflux_monotone(aphi: np.ndarray) -> None:
    """Reject an ``APHI`` whose flux derivative changes sign inside the plasma.

    A sign reversal of ``Phi'(s)`` in ``s`` in ``[0, 1]`` folds the
    ``s -> Phi`` map: two radial labels enclose the same toroidal flux, the
    flux "surfaces" re-fold, and no nested-surface equilibrium exists with
    that parameterization.  Concretely, ``phips`` crosses zero on an interior
    surface, the profile argument ``tf = MIN(1, torflux(s))`` becomes
    non-injective (pressure/iota/current evaluated at folded flux values),
    and the ``profil3d.f``-style interior guess is invalid at every multigrid
    rung. No axis recovery can repair it.

    VMEC2000 accepts such decks and marches to a written WOUT with no
    diagnosis; see :doc:`/reference/vmec2000-compatibility` for the measured
    behaviour.

    Raises :class:`vmex.core.errors.VmecInputError` (``ier_flag =
    INPUT_ERROR_FLAG``) naming the exact offending interval.
    """
    reversal = _torflux_sign_reversal(aphi)
    if reversal is None:
        return
    lo, hi = reversal
    raise VmecInputError(
        "APHI defines a non-monotonic toroidal-flux map: the flux "
        f"derivative Phi'(s) reverses sign on s in ({lo:.6f}, {hi:.6f}); "
        "s must be a flux label, so the APHI polynomial derivative may not "
        "change sign inside [0, 1]",
        hint=(
            "make the APHI flux-map derivative one-signed on [0, 1]; "
            "VMEC2000 accepts such decks and writes a NaN/garbage WOUT "
            "without diagnosis"
        ),
    )


def _torflux_functions(aphi: np.ndarray):
    """Return ``(torflux, torflux_deriv)`` from the ``APHI`` polynomial.

    VMEC2000: ``magnetic_fluxes.f``, ``torflux_deriv(x) = sum_i i*aphi(i)*
    x**(i-1)`` and ``torflux(x)`` its 101-point trapezoid integral on
    ``[0, x]``.  The default ``aphi = [1, 0, ...]`` short-circuits to the
    identity map (``profil1d.f`` behavior, exact in floating point).
    """
    aphi = np.asarray(aphi, dtype=float).ravel()
    if aphi.size == 0:
        aphi = np.asarray([1.0])
    if aphi[0] == 1.0 and not np.any(aphi[1:]):
        return (lambda x: jnp.asarray(x)), (lambda x: jnp.ones_like(jnp.asarray(x)))
    dcoef = aphi * np.arange(1, aphi.size + 1, dtype=float)

    def torflux_deriv(x):
        x = jnp.asarray(x)
        y = jnp.zeros_like(x)
        for c in dcoef[::-1]:
            y = y * x + c
        return y

    def torflux(x):
        x = jnp.asarray(x)
        h = 1e-2 * x
        xi = h[..., None] * jnp.arange(101.0)
        vals = torflux_deriv(xi)
        return h * (jnp.sum(vals, axis=-1) - 0.5 * (vals[..., 0] + vals[..., -1]))

    return torflux, torflux_deriv


def flux_profiles(
    inp: VmecInput,
    grids: RadialGrids,
    *,
    r00: Array,
    signgs: int = -1,
    lflip: bool = False,
) -> dict[str, Array]:
    """Evaluate the profil1d.f 1D profile arrays on the radial meshes.

    VMEC2000: ``profil1d.f``, with ``torflux_edge = signgs*phiedge/(2*pi)``
    (divided by ``torflux(1)`` when nonzero) and ``tf = min(torflux(s), 1)``:

    - half mesh (index 0 zeroed): ``phips = torflux_edge*torflux_deriv``,
      ``chips = torflux_edge*piota(tf)*torflux_deriv`` (``polflux_deriv``),
      ``iotas = piota(tf)``, ``icurv = Itor*pcurr(tf)`` with
      ``Itor = signgs*mu0*curtor/(2*pi*pcurr(1))`` (0 when ``|pcurr(1)| <=
      eps*|curtor|``), ``mass = mu0*pres_scale*pmass * (|phips|*r00)**gamma``
      with the ``spres_ped`` clamp, which holds the pressure for ``tf > spres_ped``
      (VMEC2000: ``s > spres_ped``; the same for the default ``APHI``);
    - full mesh: ``phipf/chipf/iotaf`` analogously;
    - flux coordinate: ``psi_half = torflux_edge*torflux(s_half)`` and
      ``psi_edge = signgs*phiedge/(2*pi)``;
    - ``lamscale = sqrt(hs*sum(phips(2:)**2))``;
    - ``lflip`` negates ``iotas`` and ``chips`` (only, profil1d.f leaves the
      full-mesh arrays unflipped).

    ``lrfp`` (RFP mode) is not supported.  Returns a dict of ``jnp`` arrays
    keyed ``phips, chips, iotas, icurv, mass, psi_half, psi_edge, phipf,
    chipf, iotaf, lamscale``.

    Raises :class:`vmex.core.errors.VmecInputError` when the ``APHI`` flux
    derivative reverses sign inside ``s`` in ``[0, 1]`` (see
    :func:`validate_torflux_monotone`); the check is host NumPy on the
    concrete coefficients, so valid decks pay nothing for the check.
    """
    validate_torflux_monotone(inp.aphi)
    dtype = grids.s_full.dtype
    ns = int(grids.s_full.shape[0])
    torflux, torflux_deriv = _torflux_functions(inp.aphi)

    two_pi = 2.0 * np.pi
    # readin.f: phiedge = phiedge*bloat; BLOAT = 0 means 1 here as there.
    bloat = inp.bloat if float(inp.bloat) != 0.0 else 1.0
    psi_edge = jnp.asarray(signgs * inp.phiedge * bloat / two_pi, dtype=dtype)
    torflux_edge = psi_edge
    tf1 = torflux(jnp.asarray(1.0, dtype=dtype))
    torflux_edge = jnp.where(tf1 != 0.0, torflux_edge / jnp.where(tf1 != 0.0, tf1, 1.0),
                             torflux_edge)

    def iota_at(x):
        return prof.iota(inp.piota_type, inp.ai, inp.ai_aux_s, inp.ai_aux_f, x,
                         bloat=inp.bloat)

    def current_at(x):
        return prof.current(inp.pcurr_type, inp.ac, inp.ac_aux_s, inp.ac_aux_f, x,
                            bloat=inp.bloat)

    def pmass_pa_at(x):
        # spres_ped clamp applied on the half-mesh flux below, not here.
        return prof.pressure(inp.pmass_type, inp.am, inp.am_aux_s, inp.am_aux_f, x,
                             pres_scale=inp.pres_scale, bloat=inp.bloat, spres_ped=1.0)

    not_axis = jnp.arange(ns) != 0

    # -- half mesh (profil1d.f DO i = 2, ns; index 1 slots stay 0) --
    tf_half = jnp.minimum(torflux(grids.s_half), 1.0)
    td_half = torflux_deriv(grids.s_half)
    iota_half = iota_at(tf_half)
    phips = jnp.where(not_axis, torflux_edge * td_half, 0.0)
    chips = jnp.where(not_axis, torflux_edge * (iota_half * td_half), 0.0)
    iotas = jnp.where(not_axis, iota_half, 0.0)

    # lamscale (profil1d.f): normalizes lambda for the Hessian scaling.
    lamscale = jnp.sqrt(grids.hs * jnp.sum(phips[1:] ** 2))

    if bool(lflip):
        iotas, chips = -iotas, -chips

    # -- full mesh --
    tf_full = jnp.minimum(torflux(grids.s_full), 1.0)
    td_full = torflux_deriv(grids.s_full)
    iotaf = iota_at(tf_full)
    phipf = torflux_edge * td_full
    chipf = torflux_edge * (iotaf * td_full)

    # -- current profile: scale to match CURTOR (profil1d.f Itor) --
    pedge = current_at(jnp.asarray(1.0, dtype=dtype))
    currv = prof.MU0 * jnp.asarray(inp.curtor, dtype=dtype)
    eps = float(np.finfo(np.float64).eps)
    valid = jnp.abs(pedge) > jnp.abs(eps * inp.curtor)
    itor = jnp.where(
        valid, signgs * currv / (two_pi * jnp.where(valid, pedge, 1.0)), 0.0
    )
    icurv = jnp.where(not_axis, itor * current_at(tf_half), 0.0)

    # -- mass profile in internal units (profil1d.f; mu0 conversion) --
    spres_ped = abs(float(inp.spres_ped))
    p_half_pa = pmass_pa_at(tf_half)
    if spres_ped < 1.0:
        p_ped_pa = pmass_pa_at(jnp.asarray(spres_ped, dtype=dtype))
        # At the flux the profile is read at; profil1d.f compares the mesh position.
        p_half_pa = jnp.where(tf_half > spres_ped, p_ped_pa, p_half_pa)
    # NaN-safe under reverse-mode AD (core.implicit traces this function in
    # phiedge/r00): vpnorm = 0 at the axis slot would make d(vpnorm**gamma)
    # produce 0 * inf = nan inside the discarded jnp.where branch.
    vpnorm = jnp.abs(phips) * jnp.asarray(r00, dtype=dtype)
    if float(inp.gamma) == 0.0:
        gamma_factor = jnp.ones_like(vpnorm)
    else:
        safe_vpnorm = jnp.where(not_axis, vpnorm, 1.0)
        gamma_factor = jnp.where(not_axis, safe_vpnorm ** inp.gamma, 0.0)
    mass = jnp.where(not_axis, prof.MU0 * p_half_pa * gamma_factor, 0.0)

    return dict(
        phips=phips, chips=chips, iotas=iotas, icurv=icurv, mass=mass,
        psi_half=torflux_edge * tf_half, psi_edge=psi_edge,
        phipf=phipf, chipf=chipf, iotaf=iotaf, lamscale=lamscale,
    )


# ---------------------------------------------------------------------------
# Interior guess (profil3d.f)
# ---------------------------------------------------------------------------


def interior_guess(
    *,
    boundary_R_cos: Array,
    boundary_R_sin: Array,
    boundary_Z_cos: Array,
    boundary_Z_sin: Array,
    raxis_c: Array,
    raxis_s: Array,
    zaxis_c: Array,
    zaxis_s: Array,
    modes: ModeTable,
    trig: TrigTables,
    s: Array,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """profil3d.f interior interpolation of boundary + axis into the volume.

    VMEC2000: ``profil3d.f`` (``lreset``), starting from ``xc = 0``:

    - ``m > 0``:  ``coeff(js) = coeff_bdy * sqrts(js)**m``  (``facj``);
    - ``m = 0``:  ``coeff(js) = s(js)*coeff_bdy + (1 - s(js))*axis`` where the
      axis coefficients enter internally scaled (``rax1*t1``); in the signed
      helical packing the net mapping is ``R_cos <- raxis_c/nscale``,
      ``R_sin <- raxis_s/nscale``, ``Z_cos <- zaxis_c/nscale``,
      ``Z_sin <- zaxis_s/nscale`` (the two profil3d.f minus signs, the
      internal ``zcs/rcs`` storage and the ``sin(m*u - n*v)`` helical basis at
      ``m = 0``, cancel);
    - lambda: zero (``profil1d.f`` zeroes the lambda block of ``xc``).

    Boundary coefficients must already be processed by
    :func:`boundary_from_input` (internal-scaled, flipped, m = 1-constrained);
    the returned state is in the same (evolution) basis.  Pure JAX and
    jit-compatible: ``modes``/``trig`` are static tables, ``s`` has a static
    shape.

    Returns ``(R_cos, R_sin, Z_cos, Z_sin, lambda_cos, lambda_sin)``,
    each of shape ``(ns, mnmax)``.
    """
    s = jnp.asarray(s)
    ns = int(s.shape[0])
    dtype = s.dtype
    m = np.asarray(modes.m, dtype=int)
    n_axis = int(np.asarray(modes.n).max(initial=0)) + 1  # = ntor + 1
    # mode_table ordering: the first ntor+1 modes are (m=0, n=0..ntor).
    assert np.all(m[:n_axis] == 0) and not np.any(m[n_axis:] == 0)

    # profil3d.f: psqrts(:, ns) = 1 (avoid round-off at the edge).
    rho = jnp.sqrt(jnp.maximum(s, 0.0))
    if ns >= 1:
        rho = rho.at[-1].set(jnp.asarray(1.0, dtype=dtype))
    m_j = jnp.asarray(m)[None, :]
    facj = jnp.where(m_j > 0, rho[:, None] ** m_j, jnp.ones((ns, m.size), dtype=dtype))

    R_cos = facj * jnp.asarray(boundary_R_cos, dtype=dtype)[None, :]
    R_sin = facj * jnp.asarray(boundary_R_sin, dtype=dtype)[None, :]
    Z_cos = facj * jnp.asarray(boundary_Z_cos, dtype=dtype)[None, :]
    Z_sin = facj * jnp.asarray(boundary_Z_sin, dtype=dtype)[None, :]

    # m = 0 axis blend, internal axis scale t1 = 1/(mscale(0)*nscale(n)).
    axis_scale = jnp.asarray(1.0 / np.asarray(trig.nscale)[:n_axis], dtype=dtype)
    blend = s[:, None]
    sm0 = 1.0 - blend

    def blend_m0(full, boundary, axis):
        row = blend * jnp.asarray(boundary, dtype=dtype)[None, :n_axis] \
            + sm0 * (jnp.asarray(axis, dtype=dtype) * axis_scale)[None, :]
        return full.at[:, :n_axis].set(row)

    R_cos = blend_m0(R_cos, boundary_R_cos, raxis_c)
    R_sin = blend_m0(R_sin, boundary_R_sin, raxis_s)
    Z_cos = blend_m0(Z_cos, boundary_Z_cos, zaxis_c)
    Z_sin = blend_m0(Z_sin, boundary_Z_sin, zaxis_s)

    lambda_cos = jnp.zeros((ns, m.size), dtype=dtype)
    lambda_sin = jnp.zeros((ns, m.size), dtype=dtype)
    return R_cos, R_sin, Z_cos, Z_sin, lambda_cos, lambda_sin


def _axis_inference_state(
    boundary: ProcessedBoundary, *, modes: ModeTable, s: Array
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Pre-blend scaled state used to seed :func:`guess_axis` (no axis yet).

    Legacy ``vmex.init_guess`` convention (the parity-proven inference
    lane): ``m > 0`` modes scale like ``sqrt(s)**m`` (profil3d.f ``facj``),
    the ``m = 0`` cos rows stay at the boundary value and the ``m = 0`` sin
    rows scale linearly in ``s``, i.e. the profil3d.f interpolation before
    any axis information is blended in.
    """
    s = jnp.asarray(s)
    dtype = s.dtype
    m_j = jnp.asarray(np.asarray(modes.m, dtype=int))[None, :]
    rho = jnp.sqrt(jnp.maximum(s, 0.0))
    rho_m = rho[:, None] ** m_j
    fac_cos = jnp.where(m_j > 0, rho_m, jnp.ones_like(rho_m))
    fac_sin = jnp.where(m_j > 0, rho_m, s[:, None] * jnp.ones_like(rho_m))
    zeros = jnp.zeros((int(s.shape[0]), int(m_j.shape[1])), dtype=dtype)
    return (
        fac_cos * jnp.asarray(boundary.R_cos, dtype=dtype)[None, :],
        fac_sin * jnp.asarray(boundary.R_sin, dtype=dtype)[None, :],
        fac_sin * jnp.asarray(boundary.Z_cos, dtype=dtype)[None, :],
        fac_sin * jnp.asarray(boundary.Z_sin, dtype=dtype)[None, :],
        zeros,
        zeros,
    )


# ---------------------------------------------------------------------------
# Axis re-guess (guess_axis.f)
# ---------------------------------------------------------------------------


def guess_axis(
    geometry: RealSpaceGeometry,
    *,
    s: Array,
    trig: TrigTables,
    signgs: int = -1,
    grid_points: int = GUESS_AXIS_GRID_POINTS,
) -> tuple[Array, Array, Array, Array]:
    """Re-guess the magnetic axis after a bad-Jacobian start (``guess_axis.f``).

    VMEC2000: ``Sources/Initialization_Cleanup/guess_axis.f``, in each zeta
    plane, scan a ``limpts x limpts`` (R, Z) grid over the LCFS bounding box
    for the axis position maximizing the *minimum* over theta of the Jacobian
    proxy

        ``tau = signgs * (ru12*(zs + z_axis') - zu12*(rs + r_axis'))``

    built from the boundary surface (``js = ns``) and the mid surface
    (``js = ns12 = (ns+1)/2``) with ``rs = (r1b - r12)/ds + r_axis``; the
    symmetric case mirrors ``theta in (pi, 2*pi)`` from the reduced grid and
    scans only half the zeta planes, and up-down-symmetric planes fix
    ``z = 0``.  The winning per-plane positions are Fourier-projected with the
    ``nscale``-normalized zeta tables (halving ``n = 0`` and ``n = nzeta/2``).

    ``geometry`` supplies the ``totzsps`` channels (``r1/z1`` even/odd with the
    internal odd representation, and the theta derivatives for ``ru0/zu0``).
    These match the inputs of the Fortran routine. Host NumPy code (data-dependent
    grid search; runs once after a failed start), ported verbatim from the
    parity-proven ``vmex.init_guess._recompute_axis_from_state_vmec``.

    Returns physical axis coefficient arrays
    ``(raxis_c, raxis_s, zaxis_c, zaxis_s)``, each of length ``ntor + 1``.
    """
    lasym = bool(trig.lasym)
    ntheta1, ntheta2, ntheta3 = int(trig.ntheta1), int(trig.ntheta2), int(trig.ntheta3)
    s_np = np.asarray(s, dtype=float)
    ns = int(s_np.shape[0])
    if ns < 2:
        raise ValueError("guess_axis requires ns >= 2")
    r1_even = np.asarray(geometry.R_even, dtype=float)
    r1_odd = np.asarray(geometry.R_odd, dtype=float)
    z1_even = np.asarray(geometry.Z_even, dtype=float)
    z1_odd = np.asarray(geometry.Z_odd, dtype=float)
    nzeta = int(r1_even.shape[2])
    sqrts = np.sqrt(np.maximum(s_np, 0.0))
    hs = float(s_np[1] - s_np[0])
    ns12 = (ns + 1) // 2 - 1                # Fortran ns12 = (ns+1)/2, 0-based
    ds = float((ns - 1 - ns12) * hs)        # (ns - ns12)*hs in Fortran indices

    # ru0/zu0 = full-mesh theta derivatives (funct3d.f convention).
    sq3 = sqrts[:, None, None]
    ru0 = np.asarray(geometry.dR_dtheta_even) + sq3 * np.asarray(geometry.dR_dtheta_odd)
    zu0 = np.asarray(geometry.dZ_dtheta_even) + sq3 * np.asarray(geometry.dZ_dtheta_odd)

    # Boundary and mid-surface planes on the reduced theta grid.
    r1b_red = r1_even[ns - 1, :ntheta3, :] + r1_odd[ns - 1, :ntheta3, :]
    z1b_red = z1_even[ns - 1, :ntheta3, :] + z1_odd[ns - 1, :ntheta3, :]
    r12_red = r1_even[ns12, :ntheta3, :] + sqrts[ns12] * r1_odd[ns12, :ntheta3, :]
    z12_red = z1_even[ns12, :ntheta3, :] + sqrts[ns12] * z1_odd[ns12, :ntheta3, :]
    ru12_red = 0.5 * (ru0[ns - 1, :ntheta3, :] + ru0[ns12, :ntheta3, :])
    zu12_red = 0.5 * (zu0[ns - 1, :ntheta3, :] + zu0[ns12, :ntheta3, :])

    arrays = {name: np.zeros((ntheta1, nzeta)) for name in
              ("r1b", "z1b", "r12", "z12", "ru12", "zu12")}
    for name, red in (("r1b", r1b_red), ("z1b", z1b_red), ("r12", r12_red),
                      ("z12", z12_red), ("ru12", ru12_red), ("zu12", zu12_red)):
        arrays[name][:ntheta3, :] = red
    r1b, z1b = arrays["r1b"], arrays["z1b"]
    r12, z12 = arrays["r12"], arrays["z12"]
    ru12, zu12 = arrays["ru12"], arrays["zu12"]

    if not lasym:
        # Stellarator symmetry: R(v,-u) = R(2pi-v,u), Z(v,-u) = -Z(2pi-v,u).
        for iv in range(nzeta):
            ivminus = (nzeta - iv) % nzeta
            for iu in range(ntheta2, ntheta1):
                iu_r = ntheta1 - iu
                r1b[iu, iv] = r1b_red[iu_r, ivminus]
                z1b[iu, iv] = -z1b_red[iu_r, ivminus]
                r12[iu, iv] = r12_red[iu_r, ivminus]
                z12[iu, iv] = -z12_red[iu_r, ivminus]
                ru12[iu, iv] = -ru12_red[iu_r, ivminus]
                zu12[iu, iv] = zu12_red[iu_r, ivminus]

    rcom = np.zeros((nzeta,))
    zcom = np.zeros((nzeta,))
    axis_r0 = r1_even[0, 0, :]   # r1(js=1, theta=0, :) — current axis guess
    axis_z0 = z1_even[0, 0, :]

    grid_count = max(int(grid_points), 0)
    grid_frac = np.arange(grid_count, dtype=float) / float(max(grid_count - 1, 1))
    planes = range(nzeta) if lasym else range(nzeta // 2 + 1)
    for iv in planes:
        rmin, rmax = float(np.min(r1b[:, iv])), float(np.max(r1b[:, iv]))
        zmin, zmax = float(np.min(z1b[:, iv])), float(np.max(z1b[:, iv]))
        rbest = 0.5 * (rmax + rmin)
        zbest = 0.5 * (zmax + zmin)

        rs = (r1b[:, iv] - r12[:, iv]) / ds + axis_r0[iv]
        zs = (z1b[:, iv] - z12[:, iv]) / ds + axis_z0[iv]
        tau0 = ru12[:, iv] * zs - zu12[:, iv] * rs

        if grid_count > 0:
            r_grid = rmin + (rmax - rmin) * grid_frac
            if (not lasym) and (iv == 0 or iv == nzeta // 2):
                z_grid = np.zeros((1,))          # up-down symmetric plane
            else:
                z_grid = zmin + (zmax - zmin) * grid_frac
            tau = int(signgs) * (
                tau0[None, None, :]
                - ru12[:, iv][None, None, :] * z_grid[:, None, None]
                + zu12[:, iv][None, None, :] * r_grid[None, :, None]
            )
            min_tau = np.min(tau, axis=2)        # (nz_grid, nr_grid)
            max_tau = float(np.max(min_tau))
            if max_tau > 0.0:
                best_mask = min_tau == max_tau
                first_flat = int(np.argmax(best_mask.reshape(-1)))
                iz_best, ir_best = divmod(first_flat, int(r_grid.size))
                rbest = float(r_grid[ir_best])
                zbest = float(z_grid[iz_best])
                # Ties: prefer the smallest |z| (guess_axis.f mintemp==mintau).
                row_has_best = np.any(best_mask, axis=1)
                if np.any(row_has_best):
                    z_abs = np.abs(z_grid)
                    best_abs = float(np.min(z_abs[row_has_best]))
                    z_rows = np.nonzero(row_has_best & (z_abs == best_abs))[0]
                    if z_rows.size and abs(zbest) > abs(float(z_grid[int(z_rows[0])])):
                        zbest = float(z_grid[int(z_rows[0])])
            elif max_tau == 0.0:
                zero_rows = np.any(min_tau == 0.0, axis=1)
                if np.any(zero_rows):
                    z_abs = np.abs(z_grid)
                    better = zero_rows & (z_abs < abs(zbest))
                    if np.any(better):
                        best_abs = float(np.min(z_abs[better]))
                        z_rows = np.nonzero(better & (z_abs == best_abs))[0]
                        if z_rows.size:
                            zbest = float(z_grid[int(z_rows[0])])
        rcom[iv] = rbest
        zcom[iv] = zbest

    if not lasym:
        # rcom(iv) = rcom(nzeta+2-iv), zcom(iv) = -zcom(nzeta+2-iv).
        for iv in range(nzeta // 2 + 1, nzeta):
            src = nzeta - iv
            rcom[iv] = rcom[src]
            zcom[iv] = -zcom[src]

    # Fourier-project rcom/zcom (guess_axis.f; cosnv carries nscale).
    cosnv = np.asarray(trig.cosnv, dtype=float)
    sinnv = np.asarray(trig.sinnv, dtype=float)
    nscale = np.asarray(trig.nscale, dtype=float)
    dzeta = 2.0 / float(nzeta)
    raxis_c = dzeta * (cosnv.T @ rcom) / nscale
    zaxis_s = -dzeta * (sinnv.T @ zcom) / nscale
    raxis_s = -dzeta * (sinnv.T @ rcom) / nscale
    zaxis_c = dzeta * (cosnv.T @ zcom) / nscale
    ntor = int(nscale.size - 1)
    raxis_c[0] *= 0.5
    zaxis_c[0] *= 0.5
    if (nzeta % 2 == 0) and (nzeta // 2 <= ntor):
        raxis_c[nzeta // 2] *= 0.5
        zaxis_c[nzeta // 2] *= 0.5
    return (jnp.asarray(raxis_c), jnp.asarray(raxis_s),
            jnp.asarray(zaxis_c), jnp.asarray(zaxis_s))


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def _geometry_state_arrays(
    state: tuple[Array, Array, Array, Array, Array, Array],
    *,
    modes: ModeTable,
    lthreed: bool,
    lasym: bool,
    lconm1: bool,
) -> dict[str, Array]:
    """Evolution-basis ``(R_cos, R_sin, Z_cos, Z_sin, L_cos, L_sin)`` ->
    the keyword dict of :func:`vmex.core.geometry.real_space_geometry`."""
    R_cos, R_sin, Z_cos, Z_sin, lambda_cos, lambda_sin = state
    R_cos, Z_sin, R_sin, Z_cos = m1_constrained_to_physical(
        R_cos, Z_sin, R_sin, Z_cos,
        modes=modes, lthreed=lthreed, lasym=lasym, lconm1=lconm1,
    )
    ntor = int(np.abs(np.asarray(modes.n)).max(initial=0))
    return dict(
        R_cos=R_cos, R_sin=R_sin, Z_cos=Z_cos, Z_sin=Z_sin,
        lambda_cos=apply_lambda_cos_axis_closure(lambda_cos, modes=modes),
        lambda_sin=apply_lambda_axis_closure(lambda_sin, modes=modes, ntor=ntor),
    )


def _axis_arrays(inp: VmecInput, dtype) -> tuple[Array, Array, Array, Array]:
    """Dense physical axis arrays from the input (``read_indata_namelist``)."""
    return tuple(jnp.asarray(np.asarray(a, dtype=float), dtype=dtype) for a in
                 (inp.raxis_c, inp.raxis_s, inp.zaxis_c, inp.zaxis_s))


# ---------------------------------------------------------------------------
# One compiled lane for the whole pre-iteration array build
# ---------------------------------------------------------------------------
#
# ``run_setup`` reads its :class:`~vmex.core.input.VmecInput` as concrete host
# numbers (profile *kind* strings, the ``APHI`` polynomial, ``gamma`` and
# ``spres_ped`` all select host branches), so it cannot itself be wrapped in
# ``jax.jit``.  Dispatched eagerly, its array-building tail — ``radial_grids``,
# the ``readin.f`` m = 1 rotation, ``flux_profiles`` (with the profile
# evaluators underneath), ``interior_guess`` and ``odd_m_sqrt_s_scaling`` —
# asks XLA for roughly 110 single-op programs per radial rung, each with the
# fixed per-program cost of a first dispatch.  The tail below is the same
# code, called once inside one ``jax.jit``: the host numbers are closed over
# as the lane's static key, and every value a caller can vary (boundary and
# axis rows, profile coefficients, ``phiedge``/``pres_scale``/``curtor``) is
# passed as an argument, so a ladder or an optimizer sweep reuses the
# executable instead of recompiling it.
#
# The lane is compiled at XLA backend optimization level 0, and that is a
# correctness requirement rather than a speed choice.  Dispatched one op at a
# time every arithmetic step is its own XLA program, so nothing is ever
# contracted across steps; compiled as one program at the default level, LLVM
# fuses a multiply and an add into an FMA and the result moves by one ulp --
# which is a different initial guess, a different trajectory and a different
# final `fsqr`.  At level 0 the lane reproduces the op-at-a-time result bit
# for bit on every deck of the regression set.  It costs nothing: the lane
# executes for about 6 ms per radial grid, and level 0 compiles *faster*,
# which is the point of the lane in the first place.  Held by
# ``tests/test_setup_extras.py::test_setup_lane_matches_the_eager_dispatch_bit_for_bit``,
# which compares the lane against the ops dispatched one at a time and fails
# on a single ulp.
_LANE_COMPILER_OPTIONS = {"xla_backend_optimization_level": 0}


#: Profile kinds whose coefficient vector is read on the host rather than
#: traced: ``profiles._sum_cossq_count`` takes the wave count from ``c[0]``,
#: which fixes how many terms the sum has and therefore cannot be a tracer.
#: For these the coefficients join the lane key instead of its arguments.
_CONCRETE_COEFFICIENT_KINDS = frozenset(
    {"sum_cossq_s", "sum_cossq_sqrts", "sum_cossq_s_free"}
)


def _concrete_coefficients(kind: str, values) -> tuple[float, ...] | None:
    """Coefficients to bake into the lane key, or ``None`` to pass them in."""
    if str(kind) not in _CONCRETE_COEFFICIENT_KINDS:
        return None
    return tuple(float(x) for x in np.asarray(values, dtype=float).ravel())


@dataclass(frozen=True)
class _SetupLaneKey:
    """Hashable host-side key of one :func:`_setup_lane` executable.

    Exactly the values :func:`run_setup`'s tail consumes as Python numbers
    (and therefore bakes into the trace); everything else is an argument.

    ``phiedge`` is a key rather than an argument because ``flux_profiles``
    divides it by ``2*pi`` in host arithmetic when it is a Python number:
    inside a trace XLA rewrites that division into a multiply by the
    reciprocal (at every optimization level), which moves ``psi_edge`` by one
    ulp.  Keeping it host-side keeps the profile block bit-identical, which
    the same bit-for-bit test holds.
    """

    resolution: Resolution
    lconm1: bool
    lflip: bool
    signgs: int
    piota_type: str
    pcurr_type: str
    pmass_type: str
    aphi: tuple[float, ...]
    phiedge: float
    gamma: float
    spres_ped: float
    bloat: float
    ncurr: int
    am_concrete: tuple[float, ...] | None
    ai_concrete: tuple[float, ...] | None
    ac_concrete: tuple[float, ...] | None


@functools.lru_cache(maxsize=16)
def _setup_lane(key: _SetupLaneKey):
    """Return the jitted ``run_setup`` array tail for one host key.

    Cached on ``key`` alone: the mode/trig tables and the ``APHI`` polynomial
    are rebuilt once per key and closed over, so repeated solves at the same
    resolution (every rung of a ladder, every trial of an optimization) hit
    both this cache and ``jax.jit``'s own.
    """
    res = key.resolution
    modes = mode_table(res.mpol, res.ntor)
    trig = trig_tables(res)
    aphi = np.asarray(key.aphi, dtype=float)

    def coefficients(name, concrete):
        return np.asarray(concrete, dtype=float) if concrete is not None else None

    am_c = coefficients("am", key.am_concrete)
    ai_c = coefficients("ai", key.ai_concrete)
    ac_c = coefficients("ac", key.ac_concrete)

    def tail(dyn: dict[str, Array]) -> RunSetup:
        shim = types.SimpleNamespace(
            aphi=aphi, bloat=key.bloat, gamma=key.gamma,
            spres_ped=key.spres_ped,
            phiedge=key.phiedge, pres_scale=dyn["pres_scale"],
            curtor=dyn["curtor"],
            pmass_type=key.pmass_type,
            am=dyn["am"] if am_c is None else am_c,
            am_aux_s=dyn["am_aux_s"], am_aux_f=dyn["am_aux_f"],
            piota_type=key.piota_type,
            ai=dyn["ai"] if ai_c is None else ai_c,
            ai_aux_s=dyn["ai_aux_s"], ai_aux_f=dyn["ai_aux_f"],
            pcurr_type=key.pcurr_type,
            ac=dyn["ac"] if ac_c is None else ac_c,
            ac_aux_s=dyn["ac_aux_s"], ac_aux_f=dyn["ac_aux_f"],
        )
        grids = radial_grids(res.ns)
        bR_cos, bR_sin, bZ_cos, bZ_sin = _boundary_m1_constrain(
            dyn["bR_cos"], dyn["bR_sin"], dyn["bZ_cos"], dyn["bZ_sin"],
            modes=modes, lthreed=res.lthreed, lasym=res.lasym,
            lconm1=key.lconm1,
        )
        profiles_1d = flux_profiles(
            shim, grids, r00=dyn["r00"], signgs=key.signgs, lflip=key.lflip,
        )
        state = interior_guess(
            boundary_R_cos=bR_cos, boundary_R_sin=bR_sin,
            boundary_Z_cos=bZ_cos, boundary_Z_sin=bZ_sin,
            raxis_c=dyn["raxis_c"], raxis_s=dyn["raxis_s"],
            zaxis_c=dyn["zaxis_c"], zaxis_s=dyn["zaxis_s"],
            modes=modes, trig=trig, s=grids.s_full,
        )
        return RunSetup(
            s_full=grids.s_full, s_half=grids.s_half, sqrts=grids.sqrts,
            shalf=grids.shalf, sm=grids.sm, sp=grids.sp, hs=grids.hs,
            scalxc=odd_m_sqrt_s_scaling(grids.s_full, res.mpol),
            phips=profiles_1d["phips"], chips=profiles_1d["chips"],
            iotas=profiles_1d["iotas"], icurv=profiles_1d["icurv"],
            mass=profiles_1d["mass"], psi_half=profiles_1d["psi_half"],
            psi_edge=profiles_1d["psi_edge"], phipf=profiles_1d["phipf"],
            chipf=profiles_1d["chipf"], iotaf=profiles_1d["iotaf"],
            lamscale=profiles_1d["lamscale"],
            boundary_R_cos=bR_cos, boundary_R_sin=bR_sin,
            boundary_Z_cos=bZ_cos, boundary_Z_sin=bZ_sin,
            raxis_c=dyn["raxis_c"], raxis_s=dyn["raxis_s"],
            zaxis_c=dyn["zaxis_c"], zaxis_s=dyn["zaxis_s"],
            R_cos=state[0], R_sin=state[1], Z_cos=state[2], Z_sin=state[3],
            lambda_cos=state[4], lambda_sin=state[5],
            signgs=key.signgs, lflip=key.lflip,
            lasym=bool(res.lasym), lthreed=bool(res.lthreed),
            lconm1=key.lconm1, ncurr=key.ncurr, aphi=key.aphi,
        )

    return jax.jit(tail, compiler_options=_LANE_COMPILER_OPTIONS)


def _setup_lane_inputs(
    inp: VmecInput,
    scaled: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    r00: float,
    axis: tuple[Array, Array, Array, Array],
    *,
    dtype,
) -> dict[str, Array]:
    """Argument dict of :func:`_setup_lane`'s tail (everything traceable)."""
    def arr(value):
        return jnp.asarray(
            np.asarray([] if value is None else value, dtype=float), dtype=dtype
        )

    return dict(
        bR_cos=arr(scaled[0]), bR_sin=arr(scaled[1]),
        bZ_cos=arr(scaled[2]), bZ_sin=arr(scaled[3]),
        raxis_c=axis[0], raxis_s=axis[1], zaxis_c=axis[2], zaxis_s=axis[3],
        r00=jnp.asarray(r00),
        pres_scale=jnp.asarray(float(inp.pres_scale)),
        curtor=jnp.asarray(float(inp.curtor)),
        am=arr(inp.am), am_aux_s=arr(inp.am_aux_s), am_aux_f=arr(inp.am_aux_f),
        ai=arr(inp.ai), ai_aux_s=arr(inp.ai_aux_s), ai_aux_f=arr(inp.ai_aux_f),
        ac=arr(inp.ac), ac_aux_s=arr(inp.ac_aux_s), ac_aux_f=arr(inp.ac_aux_f),
    )


def run_setup(
    inp: VmecInput,
    resolution: Resolution,
    *,
    lconm1: bool = True,
    infer_axis_if_missing: bool = True,
    use_fft: bool = False,
) -> RunSetup:
    """Build the complete pre-iteration setup for one radial resolution.

    VMEC2000: the ``readin.f`` boundary processing + ``profil1d.f`` +
    ``profil3d.f`` initialization sequence of ``runvmec.f``/``eqsolve.f``.

    Parameters
    ----------
    inp:
        Parsed input (:class:`vmex.core.input.VmecInput`); its fields are
        consumed as concrete host numbers (setup runs once per solve).
    resolution:
        Static resolution; ``resolution.ns`` selects the multigrid stage.
    lconm1:
        Apply the m = 1 constraint conversion (VMEC2000 default T).
    infer_axis_if_missing:
        When every input axis coefficient is zero, run :func:`guess_axis` on
        the zero-axis interior guess and re-blend.  This is an explicit
        geometry/setup convenience; production solver construction passes
        ``False`` because VMEC2000 starts from the supplied zero axis and
        calls ``guess_axis`` exactly once after its first bad-Jacobian or
        high-force control transfer.

    Returns
    -------
    :class:`RunSetup` (see its docstring for the field-by-field contract).
    """
    dtype = jax.dtypes.canonicalize_dtype(jnp.float64)
    scaled, r00, lflip = _boundary_host_arrays(
        inp, modes=mode_table(resolution.mpol, resolution.ntor),
        trig=trig_tables(resolution),
    )
    if float(inp.bloat) not in (0.0, 1.0) and int(inp.ncurr) != 1:
        raise VmecInputError(
            f"BLOAT = {float(inp.bloat):g} needs NCURR = 1 (found NCURR = {int(inp.ncurr)}); "
            "VMEC2000 stops on this deck (initialize_vmec_arrays.f, ier_flag 3)",
            hint="set BLOAT = 1, or prescribe the current profile (NCURR = 1)")
    key = _SetupLaneKey(
        resolution=resolution, lconm1=bool(lconm1), lflip=lflip, signgs=-1,
        piota_type=str(inp.piota_type), pcurr_type=str(inp.pcurr_type),
        pmass_type=str(inp.pmass_type),
        aphi=tuple(float(x) for x in np.asarray(inp.aphi, dtype=float).ravel()),
        phiedge=float(inp.phiedge), gamma=float(inp.gamma), spres_ped=float(inp.spres_ped),
        bloat=float(inp.bloat), ncurr=int(inp.ncurr),
        am_concrete=_concrete_coefficients(inp.pmass_type, inp.am),
        ai_concrete=_concrete_coefficients(inp.piota_type, inp.ai),
        ac_concrete=_concrete_coefficients(inp.pcurr_type, inp.ac),
    )
    lane = _setup_lane(key)

    axis = _axis_arrays(inp, dtype)
    setup = lane(_setup_lane_inputs(inp, scaled, r00, axis, dtype=dtype))

    axis_missing = not any(
        bool(np.any(np.asarray(a, dtype=float) != 0.0)) for a in
        (inp.raxis_c, inp.raxis_s, inp.zaxis_c, inp.zaxis_s)
    )
    if axis_missing and bool(infer_axis_if_missing) and resolution.ns >= 2:
        # guess_axis.f is a host grid search (data-dependent argmax), so this
        # rarely-taken branch stays outside the lane and re-enters it with the
        # inferred axis (a cache hit: same key, same argument structure).
        modes = mode_table(resolution.mpol, resolution.ntor)
        trig = trig_tables(resolution)
        boundary = ProcessedBoundary(
            R_cos=setup.boundary_R_cos, R_sin=setup.boundary_R_sin,
            Z_cos=setup.boundary_Z_cos, Z_sin=setup.boundary_Z_sin,
            r00=jnp.asarray(r00), signgs=setup.signgs, lflip=setup.lflip,
        )
        geom = real_space_geometry(
            **_geometry_state_arrays(
                _axis_inference_state(boundary, modes=modes, s=setup.s_full),
                modes=modes, lthreed=bool(resolution.lthreed),
                lasym=bool(resolution.lasym), lconm1=bool(lconm1),
            ),
            modes=modes, trig=trig, s=setup.s_full, use_fft=use_fft,
        )
        axis = guess_axis(
            geom, s=setup.s_full, trig=trig, signgs=setup.signgs,
        )
        setup = lane(_setup_lane_inputs(inp, scaled, r00, axis, dtype=dtype))

    return setup
