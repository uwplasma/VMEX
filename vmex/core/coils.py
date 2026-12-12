"""Filamentary coils for a VMEC equilibrium: ``vmex --coils`` (ESSOS).

:func:`optimize_coils` runs ESSOS's ``optimize_coils_for_wout``: ``coils_per_half_period``
stellarator-symmetric Fourier coils are fitted to the boundary of a wout with L-BFGS-B, minimizing the mean
``|B.n|/|B|`` plus penalties on coil length, curvature, coil-coil distance and coil-boundary distance, and
their currents are scaled to the on-axis field of the wout.  The thresholds follow the SIMSOPT stage-two example
(``examples/2_Intermediate/stage_two_optimization.py``, the Landreman-Paul QA of arXiv:2108.03711) in units of
the major radius ``R`` of the boundary: initial circles of radius at least ``R / 2``, curvature ``5 / R``, coil-coil
distance ``R / 10`` and coil-boundary distance ``3 R / 10``.  VMEX adds the weights of the penalties, the
direction of the currents, the report of :func:`coil_report` (exact coil-coil distance, linking number, normal
field on a finer grid), the figures and the command.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import time
from functools import cache
from importlib.metadata import version
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from .._compat import require_optional

COILS_PER_HALF_PERIOD = 4
ORDER = 5
MAXEVAL = 500
_PROGRESS_INTERVAL_S = 5.0
# Boundary points per field period of the report grid.
REPORT_GRID = 64
TERMS = ("normal field", "length", "curvature", "coil-coil distance", "coil-boundary distance")
# Weights of the penalty terms of the ESSOS coil optimization (length, curvature, coil-coil and coil-boundary distance).  With
# unit weights the coils end 10% inside the coil-coil threshold on the Landreman-Paul QA and some designs link;
# weights 10, 10, 100 and 100 hold every threshold to about 5% at the same normal field
# (docs/howto/optimize-coils.md).
WEIGHTS = {"length_weight": 10.0, "curvature_weight": 10.0, "coil_distance_weight": 100.0,
           "surface_distance_weight": 100.0}


def _one_host_device() -> None:
    """Give JAX one CPU device, unless the caller chose a count.

    ESSOS asks for one CPU device per core on import, which pays for tracing.  An optimization runs on one device, and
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
    if not np.isfinite(R) or R <= 0:
        raise ValueError("the wout boundary has no positive finite major radius")
    return {"major_radius_m": R, "minor_radius_m": R / 2, "max_length_m": 1.5 * np.pi * R,
            "max_curvature_per_m": 5 / R, "min_coil_distance_m": R / 10, "min_surface_distance_m": 0.3 * R}


def _boundary_sections(wout: Any, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample the symmetric boundary in R-Z at each cylindrical azimuth in radians."""
    m, n = np.asarray(wout.xm), np.asarray(wout.xn)
    theta = np.linspace(0, 2 * np.pi, max(128, 16 * int(np.max(m))), endpoint=False)
    poloidal, toroidal = theta[:, None] * m, phi[:, None] * n
    cm, sm, cn, sn = np.cos(poloidal), np.sin(poloidal), np.cos(toroidal), np.sin(toroidal)
    r, z = np.asarray(wout.rmnc)[-1], np.asarray(wout.zmns)[-1]
    return (cn * r) @ cm.T + (sn * r) @ sm.T, (cn * z) @ sm.T - (sn * z) @ cm.T


def _seed_geometry(wout: Any, count: int, R: float, radius: float | None) -> tuple[float, float, float]:
    """Seed radius, radial gap beyond the sampled sections, and circle-to-circle distance, all in metres."""
    total_coils = 2 * int(wout.nfp) * count
    # Match ESSOS CreateEquallySpacedCurves, which starts at half a coil pitch.
    phi = (np.arange(count) + 0.5) * (2 * np.pi / total_coils)
    r, z = _boundary_sections(wout, phi)
    extent = float(np.max(np.hypot(r - R, z)))
    if not np.isfinite(extent):
        raise ValueError("the wout boundary contains non-finite coordinates")
    if radius is None:
        if extent >= R:
            raise ValueError("automatic initial circles would cross the toroidal axis; set --coils-initial-radius")
        radius = R / 2 if extent < R / 2 else extent + min(0.05 * R, (R - extent) / 2)
    if radius >= R:
        raise ValueError("initial_radius must be smaller than the major radius to avoid intersecting coils")
    separation = 2 * (R - radius) * np.sin(np.pi / total_coils)
    return radius, radius - extent, float(separation)


def _coils_with_samples_inside_boundary(gamma: np.ndarray, wout: Any) -> int:
    """Count coils with at least one quadrature point inside its local plasma cross-section."""
    count = 0
    for x, y, z in gamma.transpose(0, 2, 1):
        radial, height = _boundary_sections(wout, np.arctan2(y, x))
        next_radial, next_height = np.roll(radial, -1, axis=1), np.roll(height, -1, axis=1)
        # Count crossings of the ray from each coil point toward increasing R.
        crosses_height = (height > z[:, None]) != (next_height > z[:, None])
        dz = next_height - height
        side = (radial - np.hypot(x, y)[:, None]) * dz + (z[:, None] - height) * (next_radial - radial)
        count += int(np.any(np.count_nonzero(crosses_height & (side * dz > 0), axis=1) % 2))
    return count


@dataclasses.dataclass(frozen=True)
class CoilResult:
    """Coils fitted by :func:`optimize_coils` with the quantities a user needs to judge them."""

    coils: Any = dataclasses.field(repr=False)
    summary: dict
    history: np.ndarray = dataclasses.field(repr=False)  # (iteration, TERMS): weighted terms of the objective
    bn: np.ndarray = dataclasses.field(repr=False)  # B.n/|B| on the report grid, (nphi, ntheta)
    surface: Any = dataclasses.field(repr=False)  # the report grid, one full torus
    _bmag: np.ndarray | None = dataclasses.field(default=None, repr=False)

    def save(self, stem: str | Path) -> tuple[Path, Path]:
        """Write ``<stem>_coils.json`` (ESSOS ``Coils.to_json``; ``Coils.from_json`` and
        ``vmex input --coils`` read it) and ``<stem>_coils_summary.json``."""
        stem = Path(stem)
        coils_path = stem.with_name(stem.name + "_coils.json")
        summary_path = stem.with_name(stem.name + "_coils_summary.json")
        self.coils.to_json(str(coils_path))
        summary_path.write_text(json.dumps(self.summary, indent=2, default=float) + "\n")
        return coils_path, summary_path

    def save_vtk(self, stem: str | Path) -> tuple[Path, Path]:
        """Write the plasma boundary (.vts) and full coil assembly (.vtu) for ParaView."""
        from pyevtk.hl import gridToVTK, unstructuredGridToVTK
        from pyevtk.vtk import VtkPolyLine

        stem = Path(stem)
        boundary_path = stem.with_name(f"{stem.name}_coils_boundary")
        coils_path = stem.with_name(f"{stem.name}_coils")

        def close_grid(samples):
            # Match the edges of the endpoint-free report grid at both seams.
            return np.pad(np.asarray(samples, dtype=np.float32), ((0, 1), (0, 1)), mode="wrap")[None, :, :]

        bmag = self._bmag
        if bmag is None:
            _, bmag = _boundary_coil_field(self.surface, self.coils)
        xyz = [close_grid(component) for component in np.moveaxis(np.asarray(self.surface.gamma), -1, 0)]
        boundary_file = gridToVTK(str(boundary_path), *xyz, pointData={
            "B_dot_n_over_B": close_grid(self.bn), "B_coils_T": close_grid(bmag),
        })

        gamma = np.asarray(self.coils.gamma, dtype=np.float32)
        n_coils, n_points, _ = gamma.shape
        # Repeat the first point ID to close each polyline.
        points = np.arange(n_coils * n_points, dtype=np.int32).reshape(n_coils, n_points)
        coils_file = unstructuredGridToVTK(
            str(coils_path), *(np.ascontiguousarray(component) for component in gamma.reshape(-1, 3).T),
            connectivity=np.concatenate((points, points[:, :1]), axis=1).ravel(),
            offsets=(n_points + 1) * np.arange(1, n_coils + 1, dtype=np.int32),
            cell_types=np.full(n_coils, VtkPolyLine.tid, dtype=np.uint8),
            cellData={"coil_id": np.arange(n_coils, dtype=np.int32),
                      "current_A": np.asarray(self.coils.currents, dtype=np.float32)},
            pointData={"B_mutual_T": np.asarray(_mutual_field_strength(self.coils), dtype=np.float32).ravel()},
        )
        return Path(boundary_file), Path(coils_file)


def _mutual_field_strength(coils: Any) -> Any:
    """Magnitude of the field from all other filaments at each coil sample."""
    return _mutual_field_kernel()(coils.gamma, coils.gamma_dash, coils.currents)


@cache
def _mutual_field_kernel():
    import jax
    import jax.numpy as jnp
    from essos.fields import BiotSavart_from_gamma

    @jax.jit
    def evaluate(gamma, dash, currents):
        n_coils = gamma.shape[0]
        if n_coils == 1:
            return jnp.zeros(gamma.shape[:2], dtype=gamma.dtype)

        def at_coil(i):
            # The filament field is singular at its own points. Gather only the other source coils.
            others = (i + jnp.arange(1, n_coils)) % n_coils
            field = BiotSavart_from_gamma(gamma[others], dash[others], currents=currents[others])
            return jnp.linalg.norm(jax.vmap(field.B)(gamma[i]), axis=-1)

        # Bound the number of simultaneous source-target pairs to one receiving coil.
        return jax.lax.map(at_coil, jnp.arange(n_coils))

    return evaluate


def _boundary_coil_field(surface: Any, coils: Any) -> tuple[np.ndarray, np.ndarray]:
    from essos.fields import BiotSavart
    from essos.surfaces import B_on_surface

    b = np.asarray(B_on_surface(surface, BiotSavart(coils)))
    magnitude = np.linalg.norm(b, axis=-1)
    with np.errstate(invalid="ignore"):
        bn = np.sum(b * np.asarray(surface.unitnormal), axis=-1) / magnitude
    return bn, magnitude


def _orient(coils: Any, vmec: Any) -> Any:
    """``coils`` with currents of the sign that gives the field direction of ``vmec`` on its axis.

    The optimization is blind to the sign of the currents and ESSOS scales their magnitude only; a free-boundary solve or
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
    The linking number sums ``|lk|`` over the coil pairs. The penetration check
    tests coil samples against the plasma cross-section at their azimuths.
    """
    part, bn, surface, _ = _coil_report(coils, vmec)
    return part, bn, surface


def _coil_report(coils: Any, vmec: Any) -> tuple[dict, np.ndarray, Any, np.ndarray]:
    import jax
    import jax.numpy as jnp
    import essos.objective_functions as of
    from essos.fields import BiotSavart
    from essos.surfaces import SurfaceRZFourier
    from scipy.spatial import cKDTree

    nfp = int(vmec.nfp)
    surface = SurfaceRZFourier.from_vmec(vmec, ntheta=REPORT_GRID, nphi=REPORT_GRID * nfp, close=False)
    field = BiotSavart(coils)
    bn, bmag = _boundary_coil_field(surface, coils)
    gamma, n = np.asarray(coils.gamma), len(coils.dofs_currents)  # the first n coils are the base coils
    boundary_points = cKDTree(np.asarray(surface.gamma).reshape(-1, 3))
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
        "min_coil_boundary_distance_m": float(boundary_points.query(gamma.reshape(-1, 3))[0].min()),
        "coils_with_samples_inside_boundary": _coils_with_samples_inside_boundary(gamma, vmec),
        "linking_number": int(of.loss_linkingnumber(coils)),
        "on_axis_B_T": float(jnp.mean(jnp.linalg.norm(b_wout, axis=1))),
        "coil_on_axis_B_T": float(jnp.mean(jnp.linalg.norm(b_coils, axis=1))),
        "on_axis_B_direction_cosine": float(jnp.sum(b_wout * b_coils) / jnp.sqrt(jnp.sum(b_wout**2) * jnp.sum(b_coils**2))),
    }
    return part, bn, surface, bmag


def optimize_coils(source: Any, *, coils_per_half_period: int = COILS_PER_HALF_PERIOD, order: int = ORDER,
                   max_evaluations: int = MAXEVAL, max_length: float | None = None, max_curvature: float | None = None,
                   min_coil_distance: float | None = None, min_surface_distance: float | None = None,
                   initial_radius: float | None = None, progress: TextIO | None = None) -> CoilResult:
    """Optimize coils for the boundary of a wout path or :class:`~vmex.core.wout.WoutData` (ESSOS, ``vmex --coils``).

    ``max_length`` [m], ``max_curvature`` [1/m], ``min_coil_distance`` and ``min_surface_distance`` [m] override the
    thresholds of :func:`default_targets`; ``max_evaluations`` bounds the evaluations of the objective and its
    gradient (about 1.1 per L-BFGS-B iteration).  The summary holds the settings, the quality numbers of
    :func:`coil_report`, the wall times and the versions.
    ``initial_radius`` [m] overrides the geometry-based radius of the starting circles.
    Pass a ``progress`` stream to receive settings, elapsed times and optimizer progress.
    """
    total = time.perf_counter()
    if min(coils_per_half_period, order, max_evaluations) < 1:
        raise ValueError("coils_per_half_period, order and max_evaluations must be positive")
    if initial_radius is not None and not (np.isfinite(initial_radius) and initial_radius > 0):
        raise ValueError("initial_radius must be positive and finite")
    import jax

    require_optional("essos", "coil optimization")
    _one_host_device()
    import essos.objective_functions as of

    from .problem import _run_with_progress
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
    radius, seed_gap, seed_separation = _seed_geometry(wout, int(coils_per_half_period),
                                                       targets["major_radius_m"], initial_radius)
    targets["minor_radius_m"] = radius
    weights = dict(zip(TERMS[1:], WEIGHTS.values()))
    optimizer_options = {}
    if progress is not None:
        print(
            f" Boundary major radius {targets['major_radius_m']:.4g} m, "
            f"initial coil radius {targets['minor_radius_m']:.4g} m, {int(wout.nfp)} field periods.",
            file=progress, flush=True,
        )
        print(
            f" Targets | max length {targets['max_length_m']:.4g} m, max curvature {targets['max_curvature_per_m']:.4g} 1/m, "
            f"min coil-coil separation {targets['min_coil_distance_m']:.4g} m, "
            f"min coil-boundary separation {targets['min_surface_distance_m']:.4g} m.",
            file=progress, flush=True,
        )
        print(" Penalty weights | " + ", ".join(f"{name} {weight:g}" for name, weight in weights.items()),
              file=progress, flush=True)
        if seed_gap <= 0:
            print(f" Initial circles do not enclose the sampled boundary sections (radial gap {seed_gap:.4g} m).",
                  file=progress, flush=True)
        if seed_separation < targets["min_coil_distance_m"]:
            print(f" Initial coil-coil separation {seed_separation:.4g} m is below the target.",
                  file=progress, flush=True)
        last_update = total

        def report_iteration(iteration: int, evaluations: int, loss: float) -> None:
            nonlocal last_update
            now = time.perf_counter()
            if iteration <= 1 or iteration % 10 == 0 or now - last_update >= _PROGRESS_INTERVAL_S:
                print(f"   L-BFGS-B iteration {iteration}, evaluations {evaluations}, "
                      f"objective {loss:.6g}, {now - fit_start:.1f} s elapsed", file=progress, flush=True)
                last_update = now

        if "progress" in inspect.signature(of.optimize_coils_for_wout).parameters:
            optimizer_options["progress"] = report_iteration

    def run(function, action: str, complete: str):
        return _run_with_progress(function, action=f" {action}", complete=f" {complete}",
                                  progress=progress is not None, report_interval=_PROGRESS_INTERVAL_S, stream=progress)

    if not _COMPILE_S[1]:
        jax.monitoring.register_event_duration_secs_listener(_compile_listener)
        _COMPILE_S[1] = 1.0
    compile_start, start = _COMPILE_S[0], time.perf_counter()
    vmec = run(lambda: essos_vmec_field(wout), "Preparing the equilibrium field", "Equilibrium field ready")
    fit_start = time.perf_counter()
    coils, result = run(
        lambda: of.optimize_coils_for_wout(
            vmec, coils_per_half_period=int(coils_per_half_period), order=int(order),
            max_evaluations=int(max_evaluations), **targets, **WEIGHTS, **optimizer_options),
        "Running L-BFGS-B (the first evaluation may compile JAX kernels)", "L-BFGS-B fit returned",
    )
    history = np.asarray(result["history"])[:, :len(TERMS)]
    iterations, evaluations = len(history) - 1, int(result["evaluations"])
    loss_initial, loss_final = float(history[0].sum()), float(result.get("loss_final", history[-1].sum()))
    success, message = result.get("success"), result.get("message")
    if progress is not None:
        status = ("converged" if success else "stopped without convergence") if success is not None else "stopped"
        reason = message or "termination reason unavailable from ESSOS"
        print(f" L-BFGS-B {status} ({reason}). Iterations {iterations}, evaluations {evaluations}, "
              f"objective {loss_initial:.6g} -> {loss_final:.6g}.", file=progress, flush=True)
    coils = run(lambda: _orient(coils, vmec), "Orienting coil currents", "Coil currents oriented")
    optimize_s = time.perf_counter() - start
    compile_s = _COMPILE_S[0] - compile_start
    quality, bn, surface, bmag = run(lambda: _coil_report(coils, vmec), "Computing final coil quality", "Coil quality computed")
    devices = jax.devices()
    summary = {
        "settings": {"coils_per_half_period": int(coils_per_half_period), "order": int(order),
                     "max_evaluations": int(max_evaluations), **targets, "weights": weights},
        "initial_coil_boundary_radial_gap_m": seed_gap, "initial_coil_coil_distance_m": seed_separation,
        "nfp": int(wout.nfp), "evaluations": evaluations, "iterations": iterations,
        "optimizer_success": None if success is None else bool(success), "optimizer_message": message,
        "loss_initial": loss_initial, "loss_final": loss_final,
        "loss_terms_final": dict(zip(TERMS, history[-1].tolist())),
        **quality,
        "compile_time_s": compile_s, "optimize_time_s": optimize_s,
        "total_wall_time_s": time.perf_counter() - total, "platform": devices[0].platform, "devices": len(devices),
        "versions": {name: version(name) for name in ("vmex", "essos", "jax")},
    }
    return CoilResult(coils=coils, summary=summary, history=history, bn=bn, surface=surface, _bmag=bmag)
