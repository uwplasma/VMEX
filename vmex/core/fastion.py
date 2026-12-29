"""Fast-ion proxies ``Gamma_c`` and ``Gamma_alpha`` of VMEX equilibria: Boozer tables to NEO_JAX.

The physics lives in :func:`neo_jax.fastion.fast_ion_proxies` (Nemov et al. 2008; Velasco et al. 2021
eqs. 14-16, 25; the bounce-averaged drifts as derivatives of the second adiabatic invariant along Boozer
field lines).  This module is the adapter: solver state or wout to the Boozer spectra of five neighbouring
half-mesh rows around each requested surface (the quartic radial fit of ``|B|``, ``iota`` and ``G + iota I``
is inside the kernel), and the least-squares terms.  Surfaces snap to the nearest half-mesh row, and
to the third row from either end when closer to the axis or the boundary; ``s`` in the result is the row used.
The Boozer tables come from the helpers of :mod:`vmex.core.neoclassical`.
Needs ``neo-jax`` (``pip install "vmex[neoclassical]"``).
"""

from __future__ import annotations

import dataclasses
import functools
import warnings
from typing import Sequence

import numpy as np

import jax
import jax.numpy as jnp

from .neoclassical import _half_mesh, _neo_boozer_data, _neo_imports, _state_boozer
from .omnigenity import _ResidualTerm
from .postprocess import nearest_flux_rows, normalized_flux_nodes, set_boozer_flux_nodes

__all__ = ["DriftAlignment", "GammaAlpha", "GammaC", "fast_ion_from_state", "fast_ion_from_wout"]


def _rows(s_half, surfaces) -> list[np.ndarray]:
    """Five consecutive half-mesh rows centred (where the mesh allows) on each surface, the lower one at a tie."""
    s = np.atleast_1d(np.asarray(surfaces, float))
    if s.size == 0 or not np.all((s > 0.0) & (s < 1.0)):
        raise ValueError("surfaces must be finite and strictly inside (0, 1)")
    if len(s_half) < 5:
        raise ValueError("the radial fit needs at least 5 half-mesh rows (ns >= 6)")
    centre = np.clip(nearest_flux_rows(np.asarray(s_half), s), 2, len(s_half) - 3)
    return [np.arange(c - 2, c + 3) for c in centre]


@functools.lru_cache(maxsize=32)
def _kernel(xm, xn, nfp, budget, floor=None):
    """One jitted kernel per mode table and budget; the mode numbers stay concrete as the kernel needs."""
    from neo_jax import BoozerData
    from neo_jax.fastion import fast_ion_proxies

    if floor is not None:
        try:
            from neo_jax.fastion import drift_alignment
        except ImportError as exc:
            raise ImportError("DriftAlignment requires a neo-jax build with neo_jax.fastion.drift_alignment") from exc

    @jax.jit
    def evaluate(arrays):
        data = BoozerData(ixm=np.asarray(xm), ixn=np.asarray(xn), nfp=nfp, **arrays)
        if floor is not None:
            return drift_alignment(data, floor, budget, return_trapped=True)
        return fast_ion_proxies(data, budget)

    return evaluate


def _concrete(values):
    """Numpy copies of ``values``, or ``None`` under a trace (guards run only on concrete data)."""
    try:
        return [np.asarray(v) for v in values]
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        return None


def _surface_trapped_fraction(bmnc, bmns, xm, xn, nfp, n=128):
    """Velasco et al. 2021 eq. 24, ``<sqrt(1 - B/B_max)>`` over the surface (Boozer Jacobian ~ 1/B^2)."""
    th = np.arange(n) * 2 * np.pi / n
    phase = th[:, None, None] * xm - (th / nfp)[None, :, None] * xn
    b = (bmnc * np.cos(phase) + bmns * np.sin(phase)).sum(-1)
    return float(np.sum(np.sqrt(1 - b / b.max()) / b**2) / np.sum(1 / b**2))


def _proxies(data, budget, s, *, floor=None):
    arrays = {f.name: getattr(data, f.name) for f in dataclasses.fields(data)
              if f.name not in ("ixm", "ixn", "nfp") and getattr(data, f.name) is not None}
    tables = _concrete(arrays.values())
    if tables is not None and not all(np.all(np.isfinite(t)) for t in tables):
        raise ValueError(f"non-finite Boozer tables at s = {s:.4g}: is the equilibrium solved and finite?")
    from neo_jax import FastIonBudget, size_budget

    # Concrete tables raise unset well slots to the field (a set max_wells below its count raises ValueError).
    bud = size_budget(data, budget or FastIonBudget())
    kernel = _kernel(tuple(np.asarray(data.ixm).tolist()), tuple(np.asarray(data.ixn).tolist()), int(data.nfp), bud, floor)
    out = tuple(v[0] for v in kernel(arrays))
    values = _concrete(out)
    if values is not None:
        if not np.all(np.isfinite(values)):
            raise ValueError(f"non-finite fast-ion proxies at s = {s:.4g}")
        # The proxies average over field lines; a line that never meets the surface maximum of |B|
        # (iota near zero or a low-order rational) misses most trapped orbits and the value is undefined.
        bmns = 0 * arrays["bmnc"] if data.bmns is None else data.bmns
        surface = _surface_trapped_fraction(np.asarray(arrays["bmnc"])[2], np.asarray(bmns)[2],
                                            np.asarray(data.ixm, float), np.asarray(data.ixn, float), int(data.nfp))
        ratio = float(values[-1]) / surface
        note = (f"at s = {s:.4g} (iota = {float(np.asarray(data.iota)[2]):.3g}) the trapped fraction on the field "
                f"lines is {ratio:.3g} of the surface value (Velasco et al. 2021 eq. 24)")
        if ratio < 0.5:
            raise ValueError(f"the field lines do not sample the surface: {note}; fast-ion proxies are not defined there")
        if ratio < 0.9:
            warnings.warn(f"{note}; raise FastIonBudget.n_transits", RuntimeWarning, stacklevel=3)
    return out


def fast_ion_from_state(state, rt, surfaces: Sequence[float] = (0.35, 0.6, 0.85), *, budget=None,
                        mboz: int = 12, nboz: int = 9) -> dict:
    """``gamma_c``, ``gamma_alpha`` and ``f_trapped`` at ``surfaces`` of a solved state (traceable).

    No setting is known to resolve the gradient of ``gamma_alpha``; only :class:`GammaAlpha` warns about it.
    """
    return _from_state(state, rt, surfaces, budget, mboz, nboz)


def _from_state(state, rt, surfaces, budget, mboz, nboz, *, floor=None):
    _neo_imports()
    from neo_jax import booz_xform_to_boozerdata_jax

    s_half = _half_mesh(rt)
    out, used = [], []
    for rows in _rows(s_half, surfaces):
        used.append(s_half[rows[2]])
        booz = _state_boozer(state, rt, s_half[rows], mboz, nboz)
        out.append(_proxies(booz_xform_to_boozerdata_jax(
            booz, mode_first=False, mode_indices=np.arange(len(booz["ixm_b"]))), budget, s_half[rows[2]], floor=floor))
    if floor is not None:
        score, ft = (jnp.stack(v) for v in zip(*out))
        return {"drift_alignment": score, "f_trapped": ft, "s": np.asarray(used)}
    gc, ga, ft = (jnp.stack(v) for v in zip(*out))
    return {"gamma_c": gc, "gamma_alpha": ga, "f_trapped": ft, "s": np.asarray(used)}


def fast_ion_from_wout(wout, surfaces: Sequence[float] = (0.35, 0.6, 0.85), *, budget=None,
                       mboz: int = 12, nboz: int = 9) -> dict:
    """The same from a (VMEX or VMEC) ``wout`` or its path, without a solve."""
    from booz_xform_jax import Booz_xform

    from .wout import read_wout

    _neo_imports()
    from neo_jax import booz_xform_to_boozerdata_jax

    wout = wout if hasattr(wout, "nfp") else read_wout(wout)

    out, used = [], []
    s_half = normalized_flux_nodes(wout.phi, wout.phipf)[1]
    for rows in _rows(s_half, surfaces):
        used.append(s_half[rows[2]])
        bx = Booz_xform(verbose=0, mboz=int(mboz), nboz=int(nboz))
        bx.read_wout_data(wout)
        set_boozer_flux_nodes(bx, wout.phi, wout.phipf)
        bx.compute_surfs = [int(r) for r in rows]
        bx.run()
        out.append(_proxies(booz_xform_to_boozerdata_jax(_neo_boozer_data(bx, rows)), budget, s_half[rows[2]]))
    gc, ga, ft = (jnp.stack(v) for v in zip(*out))
    return {"gamma_c": gc, "gamma_alpha": ga, "f_trapped": ft, "s": np.asarray(used)}


_gamma_alpha_gradient_warned = False


@jax.custom_jvp
def _warn_if_differentiated(rows):
    """``rows`` unchanged; the first derivative taken through it in a process warns."""
    return rows


@_warn_if_differentiated.defjvp
def _warn_if_differentiated_jvp(primals, tangents):
    global _gamma_alpha_gradient_warned
    if not _gamma_alpha_gradient_warned:
        _gamma_alpha_gradient_warned = True
        warnings.warn("gradient of Gamma_alpha: no setting is known to resolve this gradient. It can be wrong by a "
                      "factor of two to three and in sign; use the value of Gamma_alpha to compare designs. See "
                      "'Fast-ion confinement' in docs/reference/objectives.rst.", RuntimeWarning, stacklevel=2)
    return primals[0], tangents[0]


class GammaC(_ResidualTerm):
    """Least-squares term: one ``Gamma_c`` row per surface, cost the weighted sum of squares.

    With the two-cut rule of neo-jax 1.3.2 the gradient at 64 nodes per piece
    was 1.6 to 2 times the slope on finer grids in one case. Check both the
    well quadrature and the field-line sampling with the installed kernel.
    """

    key = "gamma_c"

    def __init__(self, surfaces=(0.35, 0.6, 0.85), *, weights=None, budget=None, mboz: int = 12, nboz: int = 9):
        self.surfaces = np.atleast_1d(np.asarray(surfaces, dtype=float))
        if np.any(np.diff(self.surfaces) <= 0.0):
            raise ValueError("increasing surfaces strictly inside (0, 1) are required")
        self.weights = None if weights is None else np.asarray(weights, dtype=float)
        if self.weights is not None and self.weights.shape != self.surfaces.shape:
            raise ValueError("weights must have the same length as surfaces")
        self.budget, self.mboz, self.nboz = budget, mboz, nboz

    def compute_state(self, state, rt) -> dict:
        """All three proxies at the surfaces."""
        return fast_ion_from_state(state, rt, self.surfaces, budget=self.budget, mboz=self.mboz, nboz=self.nboz)

    def residuals_state(self, state, rt):
        """Weighted rows of the proxy."""
        value = self.compute_state(state, rt)[self.key]
        return value if self.weights is None else jnp.sqrt(jnp.asarray(self.weights)) * value

    def total_state(self, state, rt):
        """Sum of squares of the rows."""
        rows = self.residuals_state(state, rt)
        return jnp.vdot(rows, rows)


class GammaAlpha(GammaC):
    """The same term for ``Gamma_alpha`` (Velasco et al. 2021, eq. 25), smoothed by NEO_JAX.

    This estimates births on lost trapped orbits as a fraction of all births.

    Report its value; its gradient changes sign with the grid, so don't optimize it.
    The first derivative taken through this term gives a ``RuntimeWarning``.
    """

    key = "gamma_alpha"

    def residuals_state(self, state, rt):
        """Weighted rows of the proxy."""
        return _warn_if_differentiated(super().residuals_state(state, rt))


class DriftAlignment(GammaC):
    """Trapped-orbit average of the regularized radial drift penalty, normalized to all births.

    Supply a positive ``floor`` in the common units of the bounce-averaged drifts.
    Check sensitivity to it and to the numerical budget. This term measures
    misalignment and does not predict a loss probability. Requires the optional
    ``neo_jax.fastion.drift_alignment`` kernel.
    """

    key = "drift_alignment"

    def __init__(self, surfaces=(0.35, 0.6, 0.85), *, floor: float, weights=None, budget=None,
                 mboz: int = 12, nboz: int = 9):
        super().__init__(surfaces, weights=weights, budget=budget, mboz=mboz, nboz=nboz)
        if not np.isfinite(floor) or floor <= 0:
            raise ValueError("floor must be finite and positive")
        self.floor = float(floor)

    def compute_state(self, state, rt) -> dict:
        """Return the alignment penalty, same-grid trapped fraction and actual flux rows."""
        return _from_state(state, rt, self.surfaces, self.budget, self.mboz, self.nboz, floor=self.floor)
