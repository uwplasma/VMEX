"""Filamentary coils for a VMEC equilibrium: ``vmex --coils`` (ESSOS).

:func:`optimize_coils` runs ESSOS's ``optimize_coils_for_wout``: ``coils_per_half_period``
stellarator-symmetric Fourier coils are fitted to the boundary of a wout with L-BFGS-B, minimizing the mean
``|B.n|/|B|`` plus penalties on coil length, curvature, coil-coil distance and coil-boundary distance, and
their currents are scaled to the on-axis field of the wout.  The thresholds follow the SIMSOPT stage-two example
(``examples/2_Intermediate/stage_two_optimization.py``, the Landreman-Paul QA of arXiv:2108.03711) in units of
the major radius ``R`` of the boundary: initial circles of radius ``R / 2``, curvature ``5 / R``, coil-coil
distance ``R / 10`` and coil-boundary distance ``3 R / 10``.  VMEX adds the weights of the penalties, the
direction of the currents, the report of :func:`coil_report` (exact coil-coil distance, linking number, normal
field on a finer grid), the figures and the command.
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from .._compat import require_optional

COILS_PER_HALF_PERIOD = 4
ORDER = 5
MAXEVAL = 500
# Boundary points per field period of the report grid.
REPORT_GRID = 64
TERMS = ("normal field", "length", "curvature", "coil-coil distance", "coil-boundary distance")
# Weights of the penalty terms of the ESSOS fit (length, curvature, coil-coil and coil-boundary distance).  With
# unit weights the coils end 10% inside the coil-coil threshold on the Landreman-Paul QA and some designs link;
# weights 10, 10, 100 and 100 hold every threshold to about 5% at the same normal field
# (docs/howto/optimize-coils.md).
WEIGHTS = {"length_weight": 10.0, "curvature_weight": 10.0, "coil_distance_weight": 100.0,
           "surface_distance_weight": 100.0}


def _one_host_device() -> None:
    """Give JAX one CPU device, unless the caller chose a count.

    ESSOS asks for one CPU device per core on import, which pays for tracing.  A fit runs on one device, and
    with eight devices it took 174 s against 95 s with one on eight cores (Landreman-Paul QA, 400 iterations),
    and twice the memory.  Only effective before JAX starts its backend.
    """
    import jax

    if "host_platform_device_count" in os.environ.get("XLA_FLAGS", "") or jax.config.jax_num_cpu_devices > 0:
        return
    try:
        jax.config.update("jax_num_cpu_devices", 1)
    except RuntimeError:  # the backend is already running
        pass


def default_targets(wout: Any) -> dict[str, float]:
    """Radii, length, curvature and distance thresholds scaled with the major radius ``R`` of the boundary.

    ``R`` is the ``m = n = 0`` boundary coefficient: initial circles of radius
    ``R / 2`` around a circle of radius ``R``, a length limit of
    ``3 pi R / 2``, a curvature limit of ``5 / R``, a coil-coil distance of
    ``R / 10`` and a coil-boundary distance of ``3 R / 10``.
    """
    R = float(np.asarray(wout.rmnc)[-1, 0])
    if not R > 0:
        raise ValueError("the wout boundary has no positive major radius")
    return {"major_radius_m": R, "minor_radius_m": R / 2, "max_length_m": 1.5 * np.pi * R,
            "max_curvature_per_m": 5 / R, "min_coil_distance_m": R / 10, "min_surface_distance_m": 0.3 * R}


@dataclasses.dataclass(frozen=True)
class CoilResult:
    """Coils fitted by :func:`optimize_coils` with the quantities a user needs to judge them."""

    coils: Any = dataclasses.field(repr=False)
    summary: dict
    history: np.ndarray = dataclasses.field(repr=False)  # (iteration, TERMS): weighted terms of the objective
    bn: np.ndarray = dataclasses.field(repr=False)  # B.n/|B| on the report grid, (nphi, ntheta)
    surface: Any = dataclasses.field(repr=False)  # the report grid, one full torus

    def save(self, stem: str | Path) -> tuple[Path, Path]:
        """Write ``<stem>_coils.json`` (ESSOS ``Coils.to_json``; ``Coils.from_json`` and
        ``vmex input --coils`` read it) and ``<stem>_coils_summary.json``."""
        stem = Path(stem)
        coils_path = stem.with_name(stem.name + "_coils.json")
        summary_path = stem.with_name(stem.name + "_coils_summary.json")
        self.coils.to_json(str(coils_path))
        summary_path.write_text(json.dumps(self.summary, indent=2, default=float) + "\n")
        return coils_path, summary_path


def _orient(coils: Any, vmec: Any) -> Any:
    """``coils`` with currents of the sign that gives the field direction of ``vmec`` on its axis.

    The fit is blind to the sign of the currents and ESSOS scales their magnitude only; a free-boundary solve or
    a trace in the coil field needs the direction of the wout.
    """
    import jax
    import jax.numpy as jnp
    from essos.coils import Coils
    from essos.fields import BiotSavart

    phi = jnp.linspace(0, 2 * jnp.pi / int(vmec.nfp), 16, endpoint=False)
    axis = jnp.stack([0 * phi, 0 * phi, phi], axis=1)
    dot = jnp.sum(jax.vmap(vmec.B)(axis) * jax.vmap(BiotSavart(coils).B)(jax.vmap(vmec.to_xyz)(axis)))
    if dot >= 0:
        return coils
    return Coils(curves=coils.curves, currents=-coils.dofs_currents_raw)


def coil_report(coils: Any, vmec: Any) -> tuple[dict, np.ndarray, Any]:
    """Quality numbers of ``coils`` for the boundary of ``vmec``: ``(summary part, B.n/|B|, report surface)``.

    Distances are in metres.  The coil-coil distance is exact between the
    closed polylines through the coil points (ESSOS ``coil_separation``); the
    coil-boundary distance is between the coil points and the boundary grid.
    The linking number sums ``|lk|`` over the coil pairs.
    """
    import jax
    import jax.numpy as jnp
    import essos.objective_functions as of
    from essos.fields import BiotSavart
    from essos.surfaces import BdotN_over_B, SurfaceRZFourier
    from scipy.spatial.distance import cdist

    nfp = int(vmec.nfp)
    surface = SurfaceRZFourier.from_vmec(vmec, ntheta=REPORT_GRID, nphi=REPORT_GRID * nfp, close=False)
    field = BiotSavart(coils)
    bn = np.asarray(BdotN_over_B(surface, field))
    gamma, n = np.asarray(coils.gamma), len(coils.dofs_currents)  # the first n coils are the base coils
    phi = jnp.linspace(0, 2 * jnp.pi / nfp, 16, endpoint=False)
    axis = jnp.stack([0 * phi, 0 * phi, phi], axis=1)
    b_wout = jax.vmap(vmec.B)(axis)
    b_coils = jax.vmap(field.B)(jax.vmap(vmec.to_xyz)(axis))
    part = {
        "mean_abs_B_dot_n_over_B": float(np.mean(np.abs(bn))), "max_abs_B_dot_n_over_B": float(np.max(np.abs(bn))),
        "coils": len(gamma), "lengths_m": np.asarray(coils.length)[:n].tolist(),
        "max_curvatures_per_m": np.max(np.asarray(coils.curvature), axis=1)[:n].tolist(),
        "currents_A": np.asarray(coils.currents)[:n].tolist(),
        "min_coil_coil_distance_m": float(of.coil_separation(coils)),
        "min_coil_boundary_distance_m": float(cdist(gamma.reshape(-1, 3), np.asarray(surface.gamma).reshape(-1, 3)).min()),
        "linking_number": int(of.loss_linkingnumber(coils)),
        "on_axis_B_T": float(jnp.mean(jnp.linalg.norm(b_wout, axis=1))),
        "coil_on_axis_B_T": float(jnp.mean(jnp.linalg.norm(b_coils, axis=1))),
        "on_axis_B_direction_cosine": float(jnp.sum(b_wout * b_coils) / jnp.sqrt(jnp.sum(b_wout**2) * jnp.sum(b_coils**2))),
    }
    return part, bn, surface


def optimize_coils(source: Any, *, coils_per_half_period: int = COILS_PER_HALF_PERIOD, order: int = ORDER,
                   max_evaluations: int = MAXEVAL, max_length: float | None = None, max_curvature: float | None = None,
                   min_coil_distance: float | None = None, min_surface_distance: float | None = None) -> CoilResult:
    """Fit coils to the boundary of a wout path or :class:`~vmex.core.wout.WoutData` (ESSOS, ``vmex --coils``).

    ``max_length`` [m], ``max_curvature`` [1/m], ``min_coil_distance`` and ``min_surface_distance`` [m] override the
    thresholds of :func:`default_targets`; ``max_evaluations`` bounds the evaluations of the objective and its
    gradient (about 1.1 per L-BFGS-B iteration).  The summary holds the settings, the quality numbers of
    :func:`coil_report`, the wall times and the versions.
    """
    total = time.perf_counter()
    if min(coils_per_half_period, order, max_evaluations) < 1:
        raise ValueError("coils_per_half_period, order and max_evaluations must be positive")
    import jax

    require_optional("essos", "coil optimization")
    _one_host_device()
    import essos.objective_functions as of

    if not (hasattr(of, "optimize_coils_for_wout") and hasattr(of, "coil_separation")):
        raise ImportError("coil optimization needs an ESSOS with optimize_coils_for_wout and exact coil separation "
                          "(uwplasma/ESSOS#297 and #294); run: pip install -U essos")
    from .tracing import _COMPILE_S, _compile_listener, essos_vmec_field
    from .wout import read_wout

    wout = source if hasattr(source, "rmnc") else read_wout(source)
    if bool(wout.lasym):
        raise ValueError("coil optimization needs a stellarator-symmetric equilibrium (lasym = F)")
    targets = default_targets(wout)
    for key, value in (("max_length_m", max_length), ("max_curvature_per_m", max_curvature),
                       ("min_coil_distance_m", min_coil_distance), ("min_surface_distance_m", min_surface_distance)):
        if value is not None:
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{key} must be positive and finite")
            targets[key] = float(value)
    if not _COMPILE_S[1]:
        jax.monitoring.register_event_duration_secs_listener(_compile_listener)
        _COMPILE_S[1] = 1.0
    compile_start, start = _COMPILE_S[0], time.perf_counter()
    vmec = essos_vmec_field(wout)
    coils, fit = of.optimize_coils_for_wout(
        vmec, coils_per_half_period=int(coils_per_half_period), order=int(order), max_evaluations=int(max_evaluations),
        **targets, **WEIGHTS)
    coils = _orient(coils, vmec)
    fit_s = time.perf_counter() - start
    quality, bn, surface = coil_report(coils, vmec)
    history, devices = np.asarray(fit["history"]), jax.devices()
    summary = {
        "settings": {"coils_per_half_period": int(coils_per_half_period), "order": int(order),
                     "max_evaluations": int(max_evaluations), **targets, "weights": dict(zip(TERMS[1:], WEIGHTS.values()))},
        "nfp": int(wout.nfp), "evaluations": int(fit["evaluations"]), "iterations": len(history) - 1,
        "loss_initial": float(history[0].sum()), "loss_final": float(history[-1].sum()),
        "loss_terms_final": dict(zip(TERMS, history[-1].tolist())),
        **quality,
        "compile_time_s": _COMPILE_S[0] - compile_start, "fit_time_s": fit_s,
        "total_wall_time_s": time.perf_counter() - total, "platform": devices[0].platform, "devices": len(devices),
        "versions": {name: version(name) for name in ("vmex", "essos", "jax")},
    }
    return CoilResult(coils=coils, summary=summary, history=history, bn=bn, surface=surface)
