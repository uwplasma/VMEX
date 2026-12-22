"""Publication-style diagnostic plots for new-core VMEC outputs (§5.1).

Self-contained matplotlib (Agg) figure set read from a ``wout_*.nc`` file
(or an in-memory :class:`vmex.core.wout.WoutData`):

- ``summary``   3x3 publication diagnostic set: rotational transform (full
  mesh), pressure with the confinement diagnostics ``eps_eff^(3/2)`` (NEO_JAX) and
  ``Gamma_c`` sharing one right axis (bounded-resolution radial trends,
  cached per in-memory WOUT, see :class:`ConfinementSummary`), relative
  radial force error with the equilibrium's parallel current ``<J.B>`` on its right
  axis, Mercier ``DMerc``
  and Glasser ``D_R`` with ``V''(s)`` on the right axis, a 3-D LCFS,
  a Velasco-style polar second-adiabatic-invariant map ``J(alpha, s)``, ``|B|``
  in Boozer coordinates at mid radius and on the LCFS (line contours with a
  field line of slope iota), and an equilibrium scalar card;
- ``surfaces``  flux-surface cross-sections at several zeta over one field
  period, with the magnetic axis marked;
- ``modB``      ``|B|`` contours in (zeta, theta) at mid radius and boundary;
- ``stability`` Mercier decomposition and a frozen-equilibrium pressure scan;
- ``3d``        3-D plasma boundary colored by ``|B|`` (jet colormap).

Both stellarator-symmetric and ``lasym`` (asymmetric) equilibria are
supported: the sine/cosine partner tables (``rmns``, ``zmnc``, ``bmns``,
...) are included whenever present, including in the ``D_R``
reconstruction, whose ``mercier.f`` integrals carry the full parity
content and stay guarded by their stored-``DMerc`` self-check for both
symmetry modes.  All figures use the Agg backend
at ``dpi >= 200`` and are closed after saving.  The Boozer transform behind
the summary panels runs in-process (``booz_xform_jax``) so ``vmex --plot``
needs no separate ``--booz`` pass.

Public API
----------
``plot_wout(path_or_WoutData, outdir, which=(...)) -> dict[str, Path]``
``plot_boozmn(path, outdir) -> dict[str, Path]``
``plot_tracing(result, outdir) -> dict[str, Path]``, the alpha-tracing
summary and 3-D loss figures for a :class:`~vmex.core.tracing.AlphaTracingResult`.
``plot_coils(result, outdir) -> dict[str, Path]``, the coil-optimization
summary and 3-D figures for a :class:`~vmex.core.coils.CoilResult`.
"""

from __future__ import annotations

import dataclasses
import textwrap
import time
import warnings
import weakref
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .postprocess import normalized_flux_nodes, set_boozer_flux_nodes

__all__ = [
    "ConfinementSummary",
    "plot_wout",
    "plot_boozmn",
    "plot_bootstrap_current",
    "plot_optimization_movie",
    "plot_optimization_objects",
    "plot_summary",
    "plot_surfaces",
    "plot_modB",
    "plot_stability",
    "plot_boundary_3d",
    "plot_boozmn_modB",
    "plot_boozmn_spectrum",
    "plot_boozmn_mode_profiles",
    "boozer_modB_on_surface",
    "plot_tracing",
]

_DPI = 200            # publication resolution for every saved PNG
_CMAP_3D = "jet"      # 3-D |B| surfaces (house style; STELLOPT convention)
_CMAP_MODB = "jet"    # non-filled |B| contour panels (booz_xform convention)
_CMAP_J = "viridis"   # J(alpha, s) invariant map (perceptually uniform)

#: Okabe-Ito colorblind-considerate cycle for 1-D profile lines.
_LINE_COLORS = (
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#000000", "#F0E442",
)

_MU0 = 4.0e-7 * np.pi


def plot_optimization_objects(
    path: str | Path,
    *panels: tuple[Any, ...],
    dpi: int = _DPI,
) -> Path:
    """Plot before/after surfaces and coils side by side, as a saved PNG.

    One 3-D subplot per panel, laid out in a single row 5.0 by 4.0 inches
    each.  VMEX never imports the coil library: each object draws itself
    through ``plot(ax=axis, show=False)``, so ESSOS, SIMSOPT, or any object
    with that method works.

    When an object also exposes its Cartesian points as ``gamma`` or
    ``curves.gamma`` (shape ``(..., 3)``, meters), those points set the axis
    limits: one cube per panel, centred on the panel's own bounding box and
    sized by its largest extent, with ``box_aspect (1, 1, 1)``.  Geometry is
    therefore undistorted, and a before/after pair drawn at different sizes
    stays visually comparable.  Objects without points are still drawn; they
    just do not vote on the limits.

    Parameters
    ----------
    path:
        Destination image file.  Its suffix selects the format via
        matplotlib.
    *panels:
        One or more ``(title, object, ...)`` tuples, a panel title followed
        by at least one drawable object.  Passing no panel, or a tuple
        shorter than two entries, raises :exc:`ValueError`.
    dpi:
        Output resolution, default 200 (the module's publication default).

    Returns
    -------
    The written ``path`` as a :class:`~pathlib.Path`.  The figure is saved
    and closed; nothing is displayed.
    """
    if not panels or any(len(panel) < 2 for panel in panels):
        raise ValueError("provide at least one (title, object, ...) panel")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(5.0 * len(panels), 4.0))
    for index, panel in enumerate(panels, 1):
        title, *objects = panel
        axis = figure.add_subplot(1, len(panels), index, projection="3d")
        points = []
        for object_ in objects:
            object_.plot(ax=axis, show=False)
            coordinates = getattr(object_, "gamma", None)
            if coordinates is None and hasattr(object_, "curves"):
                coordinates = getattr(object_.curves, "gamma", None)
            if coordinates is not None:
                points.append(np.asarray(coordinates).reshape(-1, 3))
        if points:
            xyz = np.concatenate(points)
            center = 0.5 * (xyz.min(axis=0) + xyz.max(axis=0))
            span = max(float(np.ptp(xyz, axis=0).max()), np.finfo(float).eps)
            axis.set_xlim(center[0] - span / 2, center[0] + span / 2)
            axis.set_ylim(center[1] - span / 2, center[1] + span / 2)
            axis.set_zlim(center[2] - span / 2, center[2] + span / 2)
            axis.set_box_aspect((1, 1, 1))
        axis.set_title(str(title))
    path = Path(path)
    figure.tight_layout(); _save_figure(figure, path, dpi=int(dpi)); plt.close(figure)
    return path


def plot_optimization_movie(
    path: str | Path,
    x_history: Sequence[np.ndarray],
    object_factory,
    *,
    color_factory=None,
    color_label: str = "surface value",
    cmap: str = "jet",
    fps: int = 10,
    max_frames: int = 50,
    dpi: int = 100,
) -> Path:
    """Animate accepted surface and coil geometries from an optimization.

    One frame per sampled optimization iterate, all drawn on a single 3-D
    axis whose limits are the cube enclosing *every* frame, so apparent
    motion is real motion, not autoscaling.  The frame title names the
    accepted-iteration index it came from.  Objects that expose an
    ``area_element`` attribute are treated as surfaces (mesh wireframe, or a
    coloured surface when ``color_factory`` is given); everything else is
    drawn as curves.

    Parameters
    ----------
    path:
        Destination file.  The suffix must be ``.gif`` (written with Pillow)
        or ``.mp4`` (written with ffmpeg, and :exc:`RuntimeError` if ffmpeg is
        not available to matplotlib).
    x_history:
        Accepted optimization points, in order.  Must be non-empty.
    object_factory:
        ``object_factory(x)`` returns one object or a sequence of objects
        exposing Cartesian points in meters through ``gamma`` or
        ``curves.gamma``, shape ``(..., 3)``.  Returning nothing with points
        raises :exc:`TypeError`.
    color_factory:
        Optional ``color_factory(x, objects)`` returning one scalar per point
        of the first surface, with exactly that surface's grid shape. This is
        what lets ``|B|``, ``B.n/|B|``, bootstrap current, or any other field
        colour the animation without VMEX importing a coil package.  Requires
        an object with ``area_element``; a shape mismatch raises
        :exc:`ValueError`.
    color_label:
        Colorbar label used when ``color_factory`` is given.
    cmap:
        Colormap for those colours, default ``jet``.  The normalization spans
        the finite values across *all* frames, so the colour scale is fixed
        for the whole animation.
    fps:
        Frames per second of the written movie (at least 1).
    max_frames:
        Upper bound on frames.  The history is subsampled uniformly to this
        many indices, always keeping the first and last (at least 2).
    dpi:
        Output resolution, default 100, deliberately below the still-figure
        default, since every frame is rendered.

    Returns
    -------
    The written ``path`` as a :class:`~pathlib.Path`.  The figure is closed
    after saving.
    """
    if not x_history:
        raise ValueError("x_history must contain at least one accepted point")
    if fps < 1 or max_frames < 2 or dpi < 1:
        raise ValueError("fps and dpi must be positive and max_frames at least 2")
    path = Path(path)
    if path.suffix.lower() not in (".gif", ".mp4"):
        raise ValueError("movie path must end in .gif or .mp4")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter, writers
    if path.suffix.lower() == ".mp4" and not writers.is_available("ffmpeg"):
        raise RuntimeError("MP4 output requires ffmpeg; use a .gif path instead")

    indices = np.unique(np.linspace(
        0, len(x_history) - 1, min(len(x_history), int(max_frames)), dtype=int))

    def coordinates(x):
        objects = object_factory(np.asarray(x, dtype=float))
        if not isinstance(objects, (tuple, list)):
            objects = (objects,)
        arrays = []
        surface_shape = None
        for object_ in objects:
            gamma = getattr(object_, "gamma", None)
            if gamma is None and hasattr(object_, "curves"):
                gamma = getattr(object_.curves, "gamma", None)
            if gamma is not None:
                kind = "surface" if hasattr(object_, "area_element") else "curves"
                array = np.asarray(gamma, dtype=float)
                arrays.append((array, kind))
                if kind == "surface" and surface_shape is None:
                    surface_shape = array.shape[:-1]
        if not arrays:
            raise TypeError("animated objects must expose gamma or curves.gamma")
        colors = None
        if color_factory is not None:
            if surface_shape is None:
                raise TypeError("surface colors require an object with area_element")
            colors = np.asarray(color_factory(np.asarray(x, dtype=float), objects), dtype=float)
            if colors.shape != surface_shape:
                raise ValueError(
                    f"surface colors have shape {colors.shape}, expected {surface_shape}")
        return arrays, colors

    frame_data = [coordinates(x_history[index]) for index in indices]
    all_points = np.concatenate([
        array.reshape(-1, 3) for arrays, _colors in frame_data
        for array, _kind in arrays])
    center = 0.5 * (all_points.min(axis=0) + all_points.max(axis=0))
    span = max(float(np.ptp(all_points, axis=0).max()), np.finfo(float).eps)
    figure = plt.figure(figsize=(5.2, 4.5)); axis = figure.add_subplot(projection="3d")
    color_map = normalization = None
    if color_factory is not None:
        from matplotlib import colormaps, colors

        finite = np.concatenate([values[np.isfinite(values)] for _arrays, values in frame_data])
        if not finite.size:
            raise ValueError("surface colors must contain at least one finite value")
        lower, upper = float(finite.min()), float(finite.max())
        if lower == upper:
            margin = max(abs(lower), 1.0) * 1.0e-12
            lower, upper = lower - margin, upper + margin
        color_map, normalization = colormaps[cmap], colors.Normalize(lower, upper)
        figure.colorbar(
            plt.cm.ScalarMappable(norm=normalization, cmap=color_map), ax=axis,
            shrink=0.65, pad=0.06, label=str(color_label))

    def draw(frame_index):
        axis.clear()
        arrays, surface_colors = frame_data[frame_index]
        colored_surface = False
        for array, kind in arrays:
            if array.ndim == 3 and array.shape[-1] == 3:
                if kind == "curves":
                    for curve in array:
                        axis.plot(*curve.T, color=_LINE_COLORS[1], linewidth=1.2)
                elif surface_colors is not None and not colored_surface:
                    axis.plot_surface(
                        array[:, :, 0], array[:, :, 1], array[:, :, 2],
                        facecolors=color_map(normalization(surface_colors)),
                        linewidth=0, antialiased=True, shade=False)
                    colored_surface = True
                else:  # surface grid
                    stride0 = max(1, array.shape[0] // 16)
                    stride1 = max(1, array.shape[1] // 16)
                    for curve in array[::stride0]:
                        axis.plot(*curve.T, color=_LINE_COLORS[0], linewidth=0.5, alpha=0.8)
                    for curve in array[:, ::stride1].transpose(1, 0, 2):
                        axis.plot(*curve.T, color=_LINE_COLORS[0], linewidth=0.5, alpha=0.8)
            else:
                axis.plot(*array.reshape(-1, 3).T, linewidth=1.2)
        axis.set_xlim(center[0] - span / 2, center[0] + span / 2)
        axis.set_ylim(center[1] - span / 2, center[1] + span / 2)
        axis.set_zlim(center[2] - span / 2, center[2] + span / 2)
        axis.set_box_aspect((1, 1, 1)); axis.set_title(f"accepted iteration {indices[frame_index]}")
        return (*axis.lines, *axis.collections)

    animation = FuncAnimation(figure, draw, frames=len(indices), interval=1000 / fps)
    if path.suffix.lower() == ".gif":
        writer = PillowWriter(fps=int(fps))
    else:
        writer = FFMpegWriter(fps=int(fps), bitrate=900)
    animation.save(path, writer=writer, dpi=int(dpi)); plt.close(figure)
    return path


def plot_bootstrap_current(path: str | Path, equilibrium, mismatch, *, dpi: int = _DPI) -> Path:
    """Compare the equilibrium's ``<J.B>`` with the Redl bootstrap model.

    A single 6.2 by 4.0 inch panel with ``s = psi/psi_edge`` on the abscissa
    and the flux-surface-averaged parallel current
    ``<J.B>`` on the ordinate in MA T m^-2 (the underlying values are in
    A T m^-2 and are divided by ``1e6`` for the plot).  Two series are drawn
    on the surfaces the ``mismatch`` term itself samples: the equilibrium's
    own current (circles, solid) from the WOUT ``jdotb`` profile, and the
    Redl analytic bootstrap prediction (squares, dashed) from the term's
    kinetic profiles and helicity.  A zero line marks the sign change.

    The annotation box reports the RMS of the pointwise difference divided by
    the larger peak magnitude of the two series, as a percentage.  That is a
    display statistic for reading the figure. It is *not* the objective's
    ``f_boot``, which uses the self-normalizing simsopt/paper denominator; see
    :class:`~vmex.core.bootstrap.RedlBootstrapMismatch`.

    Parameters
    ----------
    path:
        Destination image file.
    equilibrium:
        Anything ``mismatch.current_profiles`` accepts: an
        :class:`~vmex.core.optimize.Equilibrium`, a
        :class:`~vmex.core.wout.WoutData`, or a path to a ``wout_*.nc``.
    mismatch:
        A :class:`~vmex.core.bootstrap.RedlBootstrapMismatch`.  It owns the
        radial sampling, the kinetic profiles, and the helicity, so the figure
        shows exactly the surfaces the objective is scored on.
    dpi:
        Output resolution, default 200.

    Returns
    -------
    The written ``path`` as a :class:`~pathlib.Path`.  Rendering uses the Agg
    backend and the module's publication rcParams; the figure is closed after
    saving and nothing is displayed.
    """
    surfaces, equilibrium_current, redl_current = mismatch.current_profiles(equilibrium)
    surfaces = np.asarray(surfaces, dtype=float)
    equilibrium_current = np.asarray(equilibrium_current, dtype=float) / 1.0e6
    redl_current = np.asarray(redl_current, dtype=float) / 1.0e6
    difference = equilibrium_current - redl_current
    rms = float(np.sqrt(np.mean(difference**2)))
    scale = max(float(np.max(np.abs(np.r_[equilibrium_current, redl_current]))), 1.0e-30)
    plt = _import_matplotlib()
    with _rc_context():
        figure, axis = plt.subplots(figsize=(6.2, 4.0))
        axis.plot(surfaces, equilibrium_current, "o-", label="VMEX equilibrium")
        axis.plot(surfaces, redl_current, "s--", label="Redl bootstrap")
        axis.axhline(0.0, color="0.35", linewidth=0.8)
        axis.set(xlabel=r"$s=\psi/\psi_{\rm edge}$",
                 ylabel=r"$\langle\mathbf{J}\!\cdot\!\mathbf{B}\rangle$ [MA T m$^{-2}$]")
        axis.text(0.03, 0.95, f"normalized RMS mismatch = {rms / scale:.2%}",
                  transform=axis.transAxes, fontsize=9, va="top",
                  bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.85})
        axis.legend(frameon=True, loc="best")
        figure.tight_layout(); path = Path(path); _save_figure(figure, path, dpi=int(dpi)); plt.close(figure)
    return path


# ==========================================================================
# matplotlib / input handling
# ==========================================================================

def _import_matplotlib():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _publication_rc() -> dict[str, Any]:
    """rcParams for a consistent publication figure style (>= 11 pt text)."""
    from cycler import cycler

    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 11.0,
        "axes.titlesize": 12.0,
        "axes.labelsize": 11.0,
        "xtick.labelsize": 11.0,
        "ytick.labelsize": 11.0,
        "legend.fontsize": 11.0,
        "axes.prop_cycle": cycler(color=list(_LINE_COLORS)),
        "lines.linewidth": 1.8,
        "lines.markersize": 4.0,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
    }


def _rc_context():
    import matplotlib

    return matplotlib.rc_context(_publication_rc())


def _save_figure(figure, path, **kwargs):
    if Path(path).suffix.lower() == ".png":
        kwargs["pil_kwargs"] = {"compress_level": 1}
    figure.savefig(path, **kwargs)


def _as_wout(wout):
    """Accept a WoutData instance or a path to ``wout_*.nc``."""
    if hasattr(wout, "rmnc") and hasattr(wout, "xm"):
        return wout, "wout"
    from .wout import read_wout

    path = Path(wout)
    stem = path.stem
    name = stem[5:] if stem.startswith("wout_") else stem
    return read_wout(str(path)), name


def _ensure_outdir(outdir: str | Path) -> Path:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    return out


# ==========================================================================
# Fourier evaluation on surfaces (file conventions: phase = m*theta - xn*phi,
# with xn already carrying the nfp factor)
# ==========================================================================

def _coeff_pair(wout, primary: str, secondary: str, s_index: int | None = None):
    """Cos/sin coefficient tables; the lasym partner is zeros when absent."""
    first = np.asarray(getattr(wout, primary), dtype=float)
    second = getattr(wout, secondary, None)
    if second is None or not bool(getattr(wout, "lasym", False)):
        second = np.zeros_like(first)
    else:
        second = np.asarray(second, dtype=float)
    if s_index is None:
        return first, second
    return first[int(s_index)], second[int(s_index)]


def _eval_modes(cos_coeff, sin_coeff, xm, xn, theta, phi, *, dtheta: int = 0, dphi: int = 0):
    """Evaluate ``sum_k [c_k cos(m_k*theta - n_k*phi) + s_k sin(...)]``.

    ``theta``/``phi`` are 1-D; the result has shape (ntheta, nphi).  With
    ``dtheta=1`` or ``dphi=1`` the corresponding first angular derivative of
    the series is returned instead.
    """
    xm = np.asarray(xm, dtype=float)
    xn = np.asarray(xn, dtype=float)
    cos_coeff = None if cos_coeff is None else np.asarray(cos_coeff, dtype=float)
    sin_coeff = None if sin_coeff is None else np.asarray(sin_coeff, dtype=float)
    if dtheta or dphi:
        factor = xm if dtheta else -xn
        cos_coeff, sin_coeff = (
            None if sin_coeff is None else sin_coeff * factor,
            None if cos_coeff is None else -cos_coeff * factor,
        )
    # Angle addition avoids allocating a modes x theta x phi phase table.
    # Coefficient leading dimensions (e.g. radial surfaces) remain batched.
    mt = np.multiply.outer(np.asarray(theta), xm)
    np_ = np.multiply.outer(xn, np.asarray(phi))
    cm, sm = np.cos(mt), np.sin(mt)
    cn, sn = np.cos(np_), np.sin(np_)
    out = None
    if cos_coeff is not None:
        c = cos_coeff[..., None, :]
        out = (cm * c) @ cn + (sm * c) @ sn
    if sin_coeff is not None:
        s = sin_coeff[..., None, :]
        term = (sm * s) @ cn - (cm * s) @ sn
        out = term if out is None else out + term
    assert out is not None
    return out


def surface_rz(wout, *, s_index: int, theta: np.ndarray, phi: np.ndarray):
    """Cylindrical ``R``, ``Z`` of one full-mesh flux surface, in meters.

    Evaluates the WOUT geometry harmonics on the ``(theta, phi)`` outer
    product: ``sum_k [c_k cos(m_k theta - n_k phi) + s_k sin(...)]`` with
    ``xm``/``xn`` (``xn`` already carries ``nfp``).  The ``lasym`` partners
    ``rmns``/``zmnc`` are included when present and treated as zero otherwise.

    Parameters
    ----------
    wout:
        A :class:`~vmex.core.wout.WoutData`.
    s_index:
        Row of the full-mesh geometry tables, ``0`` (axis) to ``ns - 1``
        (last closed flux surface).
    theta, phi:
        Poloidal and geometric toroidal angle samples in radians, 1-D.

    Returns
    -------
    ``(R, Z)``, each of shape ``(theta.size, phi.size)``, in meters.
    """
    rmnc, rmns = _coeff_pair(wout, "rmnc", "rmns", s_index)
    zmns, zmnc = _coeff_pair(wout, "zmns", "zmnc", s_index)
    R = _eval_modes(rmnc, rmns, wout.xm, wout.xn, theta, phi)
    Z = _eval_modes(zmnc, zmns, wout.xm, wout.xn, theta, phi)
    return R, Z


def surface_modB(wout, *, s_index: int, theta: np.ndarray, phi: np.ndarray):
    """Field strength ``|B|`` on one half-mesh surface, in tesla.

    VMEC stores ``|B|`` on the **half mesh** and on the Nyquist mode set, so
    ``s_index`` is a row of ``bmnc``/``bmns`` and ``xm_nyq``/``xn_nyq`` are the
    mode numbers used, not the geometry tables of :func:`surface_rz`.  Row
    ``0`` of the half-mesh tables is unused padding; row ``ns - 1`` is the
    outermost half-mesh surface, half a radial cell inside the LCFS.

    Parameters
    ----------
    wout:
        A :class:`~vmex.core.wout.WoutData`.
    s_index:
        Half-mesh row, ``1`` to ``ns - 1``.
    theta, phi:
        Poloidal and geometric toroidal angle samples in radians, 1-D.

    Returns
    -------
    ``|B|`` of shape ``(theta.size, phi.size)`` in T.
    """
    bmnc, bmns = _coeff_pair(wout, "bmnc", "bmns", s_index)
    return _eval_modes(bmnc, bmns, wout.xm_nyq, wout.xn_nyq, theta, phi)


def axis_rz(wout, phi: np.ndarray):
    """Magnetic-axis curve ``R(phi)``, ``Z(phi)`` in meters.

    Sums the WOUT axis arrays directly rather than going through the surface
    tables: ``R = sum_n [raxis_cc_n cos(n nfp phi) - raxis_cs_n sin(n nfp
    phi)]`` and the matching ``Z`` from ``zaxis_cs``/``zaxis_cc``, with the
    ``lasym`` partners ``raxis_cs``/``zaxis_cc`` treated as zero when the WOUT
    does not carry them.

    Parameters
    ----------
    wout:
        A :class:`~vmex.core.wout.WoutData`.
    phi:
        Geometric toroidal angle samples in radians, 1-D.

    Returns
    -------
    ``(R, Z)``, each of shape ``phi.shape``, in meters.
    """
    phi = np.asarray(phi, dtype=float)
    raxis_cc = np.asarray(wout.raxis_cc, dtype=float)
    zaxis_cs = np.asarray(wout.zaxis_cs, dtype=float)
    n = np.arange(raxis_cc.size, dtype=float)
    angle = (-n[:, None] * float(wout.nfp)) * phi[None, :]
    raxis_cs = getattr(wout, "raxis_cs", None)
    zaxis_cc = getattr(wout, "zaxis_cc", None)
    raxis_cs = np.zeros_like(raxis_cc) if raxis_cs is None else np.asarray(raxis_cs, dtype=float)
    zaxis_cc = np.zeros_like(zaxis_cs) if zaxis_cc is None else np.asarray(zaxis_cc, dtype=float)
    R = np.sum(raxis_cc[:, None] * np.cos(angle) + raxis_cs[:, None] * np.sin(angle), axis=0)
    Z = np.sum(zaxis_cs[:, None] * np.sin(angle) + zaxis_cc[:, None] * np.cos(angle), axis=0)
    return R, Z


def _volume_second_derivative(wout) -> tuple[np.ndarray, np.ndarray]:
    """Return physical ``d²V/ds²`` on VMEC's half mesh."""
    ns = int(wout.ns)
    if ns < 4:
        raise ValueError("V'' requires at least four radial surfaces")
    s_half = normalized_flux_nodes(wout.phi, wout.phipf)[1]
    phips = np.asarray(wout.phips, dtype=float)[1:]
    vprime_half = (2.0 * np.pi) ** 2 * np.abs(np.asarray(wout.vp, dtype=float)[1:] * phips.mean() / phips)
    return s_half, np.gradient(vprime_half, s_half, edge_order=2)


def _pi_ticks(ax, axis: str = "y") -> None:
    ticks = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi]
    labels = ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"]
    if axis == "y":
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)
    else:
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)


# ==========================================================================
# Glasser D_R reconstruction from wout tables (mercier.f integrals)
# ==========================================================================

def _glasser_d_r_from_wout(wout) -> dict[str, Any]:
    """Glasser--Greene--Johnson ``D_R`` profile reconstructed from a wout file.

    Re-evaluates the ``mercier.f`` surface integrals (``tpp/tbb/tjb/tjj``)
    from the wout Fourier tables on the solver's own uniform angular grid (so
    the integrals match the stored ``DMerc`` quadrature) and assembles

        ``H   = S (tjb - tbb * mu0 <J.B>/<B.B>)``
        ``D_R = -DMerc + (H - S^2/2)^2 / S^2``     (0 where the shear vanishes)

    exactly as the traceable :func:`vmex.core.stability.glasser_d_r_state`
    (validated against it to ~1e-7 on the bundled symmetric decks, and to a
    few percent of ``D_R`` for ``lasym``, where ``D_R`` is a near-cancelling
    difference of ``DMerc``-scale integrals).  Both symmetry
    modes are supported: for ``lasym`` equilibria every field carries its
    sine/cosine partner table. This is the independent lasym-complete
    NumPy reference for the Mercier integrals.  The reconstruction is
    self-checking: the same integrals must reproduce the stored ``DMerc``
    profile; on mismatch the result is flagged invalid so callers can omit
    the curve instead of plotting an unvalidated one.
    """
    lasym = bool(getattr(wout, "lasym", False))

    def partner(name):
        table = getattr(wout, name, None)
        if not lasym or table is None:
            return None
        return np.asarray(table, dtype=float)

    ns = int(wout.ns)
    if ns < 5:
        return {"valid": False, "note": "too few surfaces for D_R", "d_r": None}
    nfp = int(wout.nfp)
    hs = 1.0 / (ns - 1)
    ohs = 1.0 / hs
    sign_jac = float(np.sign(int(wout.signgs))) if int(wout.signgs) != 0 else 1.0

    xm_nyq = np.asarray(wout.xm_nyq, dtype=float)
    xn_nyq = np.asarray(wout.xn_nyq, dtype=float)
    xm = np.asarray(wout.xm, dtype=float)
    xn = np.asarray(wout.xn, dtype=float)
    # The solver's own angular grid, recovered from the Nyquist extents
    # (VMEC2000: mnyq = ntheta1/2, nnyq = nzeta/2; an odd NZETA comes back one
    # point short).  The stored DMerc is a quadrature on that grid, so D_R
    # takes both of its terms from the same quadrature.  That grid is not
    # angularly converged in general: on the NFP=4 QI deck, raising
    # NTHETA/NZETA from 16/14 to 48 moves DMerc by 4.35% at s = 0.04.
    ntheta = max(1, 2 * int(xm_nyq.max()))
    nzeta = max(1, 2 * (int(np.max(np.abs(xn_nyq))) // max(nfp, 1)))
    theta = 2.0 * np.pi * np.arange(ntheta) / ntheta
    zeta = 2.0 * np.pi * np.arange(nzeta) / (nzeta * nfp)

    pres = _MU0 * np.asarray(wout.pres, dtype=float)  # internal units (mu0*Pa)
    phips = np.asarray(wout.phips, dtype=float)
    vp = np.asarray(wout.vp, dtype=float)
    iotas = np.asarray(wout.iotas, dtype=float)
    buco = np.asarray(wout.buco, dtype=float)
    jdotb = np.asarray(wout.jdotb, dtype=float)
    bdotb = np.asarray(wout.bdotb, dtype=float)
    dmerc_stored = np.asarray(wout.DMerc, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        phip_real = 2.0 * np.pi * phips * sign_jac
        vp_real = np.zeros_like(phip_real)
        vp_real[1:] = sign_jac * (2.0 * np.pi) ** 2 * vp[1:] / phip_real[1:]
    torcur = sign_jac * 2.0 * np.pi * buco

    shear = np.zeros(ns)
    vpp = np.zeros(ns)
    presp = np.zeros(ns)
    ip = np.zeros(ns)
    phip_full_h = 0.5 * (phip_real[2:] + phip_real[1:-1])
    if np.any(phip_full_h == 0.0):
        return {"valid": False, "note": "vanishing phip", "d_r": None}
    denom = 1.0 / (hs * phip_full_h)
    shear[1:-1] = (iotas[2:] - iotas[1:-1]) * denom
    vpp[1:-1] = (vp_real[2:] - vp_real[1:-1]) * denom
    presp[1:-1] = (pres[2:] - pres[1:-1]) * denom
    ip[1:-1] = (torcur[2:] - torcur[1:-1]) * denom

    # Half-mesh real-space tables from the (already jxbforce-filtered) wout
    # Nyquist coefficients; full-mesh geometry from rmnc/zmns (+ the lasym
    # sine/cosine partners).
    bmag = _eval_modes(wout.bmnc, partner("bmns"), xm_nyq, xn_nyq, theta, zeta)
    b2 = bmag * bmag
    gsqrt = _eval_modes(wout.gmnc, partner("gmns"), xm_nyq, xn_nyq, theta, zeta)
    bsubu = _eval_modes(wout.bsubumnc, partner("bsubumns"), xm_nyq, xn_nyq, theta, zeta)
    bsubv = _eval_modes(wout.bsubvmnc, partner("bsubvmns"), xm_nyq, xn_nyq, theta, zeta)

    # Full-mesh bsubs (sine parity + lasym cosine partner) band-limited to
    # the jxbforce force modes.
    keep = (xm_nyq <= max(int(wout.mpol) - 1, 0)) & (np.abs(xn_nyq) <= int(wout.ntor) * nfp)
    bsmns = np.asarray(wout.bsubsmns, dtype=float) * keep[None, :]
    bsmnc = partner("bsubsmnc")
    bsmnc = None if bsmnc is None else bsmnc * keep[None, :]
    bsubsu = _eval_modes(bsmnc, bsmns, xm_nyq, xn_nyq, theta, zeta, dtheta=1)
    bsubsv = _eval_modes(bsmnc, bsmns, xm_nyq, xn_nyq, theta, zeta, dphi=1)

    itheta = np.zeros_like(bsubu)
    izeta = np.zeros_like(bsubu)
    itheta[1:-1] = bsubsv[1:-1] - ohs * (bsubv[2:] - bsubv[1:-1])
    izeta[1:-1] = -bsubsu[1:-1] + ohs * (bsubu[2:] - bsubu[1:-1])
    bdotk = np.zeros_like(bsubu)
    bdotk[1:-1] = (
        itheta[1:-1] * 0.5 * (bsubu[2:] + bsubu[1:-1])
        + izeta[1:-1] * 0.5 * (bsubv[2:] + bsubv[1:-1])
    )

    rmns = partner("rmns")
    zmnc = partner("zmnc")
    R = _eval_modes(wout.rmnc, rmns, xm, xn, theta, zeta)
    Rt = _eval_modes(wout.rmnc, rmns, xm, xn, theta, zeta, dtheta=1)
    Rz = _eval_modes(wout.rmnc, rmns, xm, xn, theta, zeta, dphi=1)
    Zt = _eval_modes(zmnc, wout.zmns, xm, xn, theta, zeta, dtheta=1)
    Zz = _eval_modes(zmnc, wout.zmns, xm, xn, theta, zeta, dphi=1)

    two_pi_sq = (2.0 * np.pi) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(bdotb != 0.0, _MU0 * jdotb / np.where(bdotb != 0.0, bdotb, 1.0), 0.0)
    dmerc_recon = np.zeros(ns)
    d_r = np.zeros(ns)
    tpp_profile = np.zeros(ns)
    tbb_profile = np.zeros(ns)
    for i in range(1, ns - 1):
        phip_full = 0.5 * (phip_real[i + 1] + phip_real[i])
        gsqrt_raw = 0.5 * (gsqrt[i] + gsqrt[i + 1])
        gsqrt_full = gsqrt_raw / phip_full
        gtt = Rt[i] ** 2 + Zt[i] ** 2
        gpp = gsqrt_full**2 / (gtt * R[i] ** 2 + (Rt[i] * Zz[i] - Rz[i] * Zt[i]) ** 2)
        b2i = 0.5 * (b2[i + 1] + b2[i])
        tpp = float(np.mean(gsqrt_full / b2i)) * two_pi_sq
        tbb = float(np.mean(b2i * gsqrt_full * gpp)) * two_pi_sq
        tpp_profile[i] = tpp
        tbb_profile[i] = tbb
        bdotj_norm = np.where(gsqrt_raw != 0.0, bdotk[i] / np.where(gsqrt_raw != 0.0, gsqrt_raw, 1.0), 0.0)
        jdotb_i = bdotj_norm * gpp * gsqrt_full
        tjb = float(np.mean(jdotb_i)) * two_pi_sq
        tjj = float(np.mean(jdotb_i * bdotj_norm / b2i)) * two_pi_sq

        dmerc_recon[i] = (
            0.25 * shear[i] ** 2
            - shear[i] * (tjb - ip[i] * tbb)
            + presp[i] * (vpp[i] - presp[i] * tpp) * tbb
            + tjb**2 - tbb * tjj
        )
        if shear[i] != 0.0:
            h_glasser = shear[i] * (tjb - tbb * ratio[i])
            d_r[i] = -dmerc_stored[i] + (h_glasser - 0.5 * shear[i] ** 2) ** 2 / shear[i] ** 2

    # Self-check: consistency with the stored DMerc (same quadrature), not angular convergence.
    interior = slice(2, ns - 1)
    scale = float(np.max(np.abs(dmerc_stored[interior])))
    if scale == 0.0:
        mismatch = float(np.max(np.abs(dmerc_recon[interior])))
    else:
        mismatch = float(np.max(np.abs(dmerc_recon[interior] - dmerc_stored[interior]))) / scale
    if not np.isfinite(mismatch) or mismatch > 2.0e-2:
        return {
            "valid": False,
            "note": f"D_R self-check failed (DMerc mismatch {mismatch:.1e})",
            "d_r": None,
        }
    return {
        "valid": True, "note": "", "d_r": d_r,
        "dmerc_recon": dmerc_recon, "mismatch": mismatch,
        "vpp": vpp, "tpp": tpp_profile, "tbb": tbb_profile,
        "phip_full_h": phip_full_h,
    }


def _frozen_pressure_scan_from_wout(
    wout, d_r_info: dict[str, Any], beta: np.ndarray,
) -> dict[str, Any]:
    """Evaluate explicit ``p'`` stability terms without re-solving equilibrium."""
    beta = np.asarray(beta, dtype=float)
    if beta.ndim != 1 or beta.size < 2 or np.any(beta < 0.0):
        raise ValueError("beta must be a nonnegative 1-D array with at least two entries")
    if not d_r_info.get("valid"):
        return {"valid": False, "note": d_r_info.get("note", "D_R unavailable")}

    ns = int(wout.ns)
    hs = 1.0 / (ns - 1)
    pressure = np.asarray(wout.pres, dtype=float)
    peak_pressure = float(np.max(np.abs(pressure[1:])))
    if peak_pressure > 0.0:
        shape = pressure / peak_pressure
        profile_note = "WOUT pressure shape"
    else:
        shape = np.zeros(ns)
        shape[1:] = 1.0 - normalized_flux_nodes(wout.phi, wout.phipf)[1]
        profile_note = r"vacuum seed $p(s)\propto1-s$"

    wb = abs(float(wout.wb))
    beta_per_pa = _MU0 * hs * float(np.sum(
        np.abs(np.asarray(wout.vp, dtype=float)[1:]) * shape[1:])) / wb if wb else 0.0
    if not np.isfinite(beta_per_pa) or beta_per_pa <= 0.0:
        return {"valid": False, "note": "pressure-to-beta normalization unavailable"}

    unit_presp = np.zeros(ns)
    unit_presp[1:-1] = _MU0 * (shape[2:] - shape[1:-1]) / (
        hs * np.asarray(d_r_info["phip_full_h"], dtype=float))
    presp = (beta / beta_per_pa)[:, None] * unit_presp[None, :]
    vpp = np.asarray(d_r_info["vpp"], dtype=float)[None, :]
    tpp = np.asarray(d_r_info["tpp"], dtype=float)[None, :]
    tbb = np.asarray(d_r_info["tbb"], dtype=float)[None, :]
    dwell = presp * (vpp - presp * tpp) * tbb
    original_dwell = np.asarray(wout.DWell, dtype=float)[None, :]
    dmerc = np.asarray(wout.DMerc, dtype=float)[None, :] - original_dwell + dwell
    d_r = np.asarray(d_r_info["d_r"], dtype=float)[None, :] + original_dwell - dwell
    return {
        "valid": True, "note": profile_note, "beta": beta,
        "dwell": dwell, "dmerc": dmerc, "d_r": d_r,
    }


# ==========================================================================
# In-process Boozer transform + second-adiabatic-invariant map
# ==========================================================================

def _boozer_summary_data(
    wout,
    *,
    n_surfaces: int = 9,
    mboz: int = 16,
    nboz: int = 12,
) -> dict[str, Any]:
    """Run ``booz_xform_jax`` on a spread of half-mesh surfaces.

    Returns the Boozer ``|B|`` spectra ``bmnc_b``/``bmns_b`` with shape
    ``(ns_b, nmode)``, the per-surface ``iota``/``G``/``I`` profiles, the
    computed-surface flux labels ``s_b``, and the indices of the surfaces
    closest to ``s = 0.5`` and to the LCFS for the ``|B|`` contour panels.
    """
    from booz_xform_jax import Booz_xform

    bx = Booz_xform(
        verbose=0,
        mboz=int(mboz),
        nboz=int(nboz) if int(wout.ntor) > 0 else 1,
    )
    bx.read_wout_data(wout)
    set_boozer_flux_nodes(bx, wout.phi, wout.phipf)
    ns_in = int(bx.ns_in)
    s_in = np.asarray(bx.s_in, dtype=float)
    if s_in.size != ns_in:
        full = np.linspace(0.0, 1.0, ns_in + 1)
        s_in = 0.5 * (full[:-1] + full[1:])
    targets = np.linspace(0.1, 1.0, int(n_surfaces))
    indices = sorted(
        {int(np.argmin(np.abs(s_in - t))) for t in targets}
        | {int(np.argmin(np.abs(s_in - 0.5))), ns_in - 1}
    )
    bx.compute_surfs = indices
    bx.run()

    bmns_raw = getattr(bx, "bmns_b", None)
    bmns_b = (
        np.asarray(bmns_raw, dtype=float).T
        if bmns_raw is not None and np.size(bmns_raw) else None
    )
    s_b = np.asarray(bx.s_b, dtype=float)
    iota_b = np.asarray(bx.iota, dtype=float)[np.asarray(indices, dtype=int)]
    from .neoclassical import _neo_boozer_data

    neo_booz = _neo_boozer_data(bx, indices)
    return {
        "bmnc_b": np.asarray(bx.bmnc_b, dtype=float).T,
        "bmns_b": bmns_b,
        "xm_b": np.asarray(bx.xm_b, dtype=int),
        "xn_b": np.asarray(bx.xn_b, dtype=int),
        "iota_b": iota_b,
        "G_b": np.asarray(bx.Boozer_G, dtype=float),
        "I_b": np.asarray(bx.Boozer_I, dtype=float),
        "s_b": s_b,
        "nfp": int(bx.nfp),
        "index_mid": int(np.argmin(np.abs(s_b - 0.5))),
        "index_lcfs": int(s_b.size - 1),
        "mboz": int(mboz),
        "nboz": int(nboz),
        "neo_booz": neo_booz,
    }


# ==========================================================================
# Confinement summary (effective ripple + Gamma_c) with a bounded cache
# ==========================================================================

#: Compact ``Gamma_c`` sampling for the summary trend panel — radial ordering
#: quality, not publication numbers (the value carries the resolution scatter documented in
#: :func:`vmex.core.fastion.fast_ion_from_wout`).
_GAMMA_C_DIAGNOSTIC = dict(
    n_lines=8, n_transits=3, nodes_per_period=16, n_panel=16, n_level=16, n_well=24, n_dense=48)

#: Radial targets of the summary ``Gamma_c`` profile (snapped to distinct
#: interior full-mesh rows of the WOUT grid).
_GAMMA_C_TARGETS = (0.25, 0.5, 0.7, 0.9)


@dataclasses.dataclass(frozen=True)
class ConfinementSummary:
    """One bundle of the summary figure's confinement diagnostics.

    The two keys used throughout are ``"epsilon_effective"`` and
    ``"gamma_c"``.  Both diagnostics are dimensionless, and both are optional:
    an unavailable one is ``None`` with its reason recorded, never a zero.

    Attributes
    ----------
    surfaces:
        Radial grid of each diagnostic, keyed by name.  The two grids differ
        because the diagnostics live on different native meshes: the effective
        ripple on the Boozer half-mesh surfaces of the shared summary
        transform, ``Gamma_c`` on distinct interior full-mesh rows.  Only
        valid diagnostics get an entry, and the values are ``s =
        psi/psi_edge``.
    epsilon_effective:
        ``eps_eff^(3/2)``, the NEO effective-ripple measure of 1/nu neoclassical
        transport, on ``surfaces["epsilon_effective"]``.  Non-finite and
        non-positive samples are already dropped.  ``None`` when unavailable.
    gamma_c:
        The fast-ion confinement proxy of :mod:`vmex.core.fastion` on
        ``surfaces["gamma_c"]``.  Deliberate NaN rows (a degenerate
        field-line map at ``iota`` near zero) are already dropped.  ``None``
        when unavailable.
    validity:
        Whether each diagnostic produced a usable profile.
    notes:
        Empty string when valid; otherwise why not, a missing optional
        dependency, an unsupported symmetry, or the exception type raised.
        Print it rather than plotting a placeholder value.
    timing:
        Wall-clock seconds spent on each diagnostic, including the failed
        attempts.
    """

    surfaces: dict[str, np.ndarray]
    epsilon_effective: np.ndarray | None
    gamma_c: np.ndarray | None
    validity: dict[str, bool]
    notes: dict[str, str]
    timing: dict[str, float]


#: Bounded cache of :func:`confinement_summary` results.  Keyed by WOUT
#: identity — ``id`` for hashing plus a weak reference for liveness, so a
#: cached entry never keeps a WOUT alive and a recycled ``id`` can never
#: alias a collected one — plus every setting that feeds the numbers: Boozer
#: resolution, NEO configuration, and the ``Gamma_c`` sampling.  Repeated
#: summary generation for the same in-memory WOUT reuses the computed
#: profiles instead of recompiling and re-running the diagnostics.
_CONFINEMENT_CACHE: OrderedDict[
    tuple, tuple[weakref.ref, ConfinementSummary]] = OrderedDict()
_CONFINEMENT_CACHE_SIZE = 4


def _confinement_cache_get(key: tuple, wout) -> ConfinementSummary | None:
    for cached in [k for k, (ref, _) in _CONFINEMENT_CACHE.items() if ref() is None]:
        del _CONFINEMENT_CACHE[cached]
    hit = _CONFINEMENT_CACHE.get(key)
    if hit is None or hit[0]() is not wout:
        return None
    _CONFINEMENT_CACHE.move_to_end(key)
    return hit[1]


def _confinement_cache_put(key: tuple, wout, value: ConfinementSummary) -> None:
    _CONFINEMENT_CACHE[key] = (weakref.ref(wout), value)
    while len(_CONFINEMENT_CACHE) > _CONFINEMENT_CACHE_SIZE:
        _CONFINEMENT_CACHE.popitem(last=False)


def _neo_surface_subset(neo_booz: dict[str, Any]) -> dict[str, Any]:
    """Two fewer, evenly spread Boozer surfaces for the summary's NEO trend.

    NEO is the slowest summary diagnostic, so the effective-ripple trend
    drops two of the shared transform's surfaces (keeping the innermost and
    the LCFS); the ``J`` map and ``|B|`` panels keep all of them.
    """
    ns_b = int(neo_booz.get("ns_b", 0))
    if ns_b <= 3:
        return neo_booz
    keep = np.unique(np.round(np.linspace(0, ns_b - 1, ns_b - 2)).astype(int))
    subset = dict(neo_booz, ns_b=int(keep.size))
    for key in ("iota_b", "buco_b", "bvco_b", "s_b"):
        subset[key] = np.asarray(neo_booz[key])[keep]
    for key in ("rmnc_b", "zmns_b", "pmns_b", "bmnc_b",
                "rmns_b", "zmnc_b", "pmnc_b", "bmns_b"):
        if key in neo_booz:
            subset[key] = np.asarray(neo_booz[key])[:, keep]
    return subset


def _epsilon_effective_profile(booz: dict[str, Any] | None, note: str):
    """``(s, eps_eff^{3/2}, note)`` from the shared summary Boozer result."""
    if booz is None:
        return None, None, note or "Boozer transform unavailable"
    if booz.get("neo_booz") is None:
        return None, None, "NEO Boozer tables unavailable"
    try:
        from .neoclassical import epsilon_effective_3_2_from_boozer

        surfaces, values = epsilon_effective_3_2_from_boozer(_neo_surface_subset(booz["neo_booz"]))
    except Exception as exc:  # noqa: BLE001 - summary stays usable without the ripple
        return None, None, f"effective-ripple evaluation failed: {type(exc).__name__}: {exc}"
    surfaces = np.asarray(surfaces, dtype=float)
    values = np.asarray(values, dtype=float)
    keep = np.isfinite(values) & (values > 0.0)
    if not keep.any():
        return None, None, "no finite positive effective ripple"
    return surfaces[keep], values[keep], ""


def _gamma_c_profile(wout):
    """``(s, Gamma_c, note)`` on distinct interior rows of the WOUT grid."""
    ns = int(wout.ns)
    try:
        full, half = normalized_flux_nodes(wout.phi, wout.phipf)
        rows = sorted({
            min(max(int(np.argmin(np.abs(full - target))), 2), ns - 2)
            for target in _GAMMA_C_TARGETS
        })
        from neo_jax.fastion import FastIonBudget

        from .fastion import fast_ion_from_wout

        out = fast_ion_from_wout(
            wout, surfaces=tuple(half[row - 1] for row in rows),
            budget=FastIonBudget(**_GAMMA_C_DIAGNOSTIC))
    except Exception as exc:  # noqa: BLE001 - summary stays usable without it
        return None, None, f"Gamma_c evaluation failed: {type(exc).__name__}"
    surfaces = np.asarray(out["s"], dtype=float)
    values = np.asarray(out["gamma_c"], dtype=float)
    # NaN rows are deliberate poison (iota ~ 0 field-line map): drop, never
    # draw as zero.
    keep = np.isfinite(values)
    if not keep.any():
        return None, None, "no surface returned a finite Gamma_c"
    return surfaces[keep], values[keep], ""


def confinement_summary(wout, booz: dict[str, Any] | None, *, booz_note: str = "") -> ConfinementSummary:
    """Effective ripple + ``Gamma_c`` radial trends of one WOUT, cached.

    ``booz`` is the shared :func:`_boozer_summary_data` result (or ``None``
    with ``booz_note`` saying why), so the effective ripple rides the one
    Boozer transform the summary figure already ran; ``Gamma_c`` uses its
    Boozer-spectrum route (:func:`vmex.core.fastion.fast_ion_from_wout`,
    five neighbouring rows per surface).  Results are
    cached per in-memory WOUT and settings (see ``_CONFINEMENT_CACHE``).
    """
    key = None
    try:
        weakref.ref(wout)
        key = (
            id(wout),
            None if booz is None else (booz["mboz"], booz["nboz"], len(booz["s_b"])),
            tuple(sorted(_GAMMA_C_DIAGNOSTIC.items())), _GAMMA_C_TARGETS,
        )
    except TypeError:
        pass  # non-weakref-able stand-ins (tests): compute uncached
    if key is not None:
        hit = _confinement_cache_get(key, wout)
        if hit is not None:
            return hit

    timing: dict[str, float] = {}
    start = time.perf_counter()
    eps_s, eps, eps_note = _epsilon_effective_profile(booz, booz_note)
    timing["epsilon_effective"] = time.perf_counter() - start
    start = time.perf_counter()
    gamma_s, gamma, gamma_note = _gamma_c_profile(wout)
    timing["gamma_c"] = time.perf_counter() - start

    surfaces = {}
    if eps is not None:
        surfaces["epsilon_effective"] = eps_s
    if gamma is not None:
        surfaces["gamma_c"] = gamma_s
    summary = ConfinementSummary(
        surfaces=surfaces,
        epsilon_effective=eps,
        gamma_c=gamma,
        validity={
            "epsilon_effective": eps is not None, "gamma_c": gamma is not None},
        notes={"epsilon_effective": eps_note, "gamma_c": gamma_note},
        timing=timing,
    )
    if key is not None:
        _confinement_cache_put(key, wout, summary)
    return summary


def _confinement_panel(ax, conf: ConfinementSummary):
    """Overlay the confinement profiles on the pressure panel's right axis.

    Returns the twin axis and its lines.  ``eps_eff^{3/2}`` and ``Gamma_c``
    share one dimensionless right axis with distinct markers/linestyles; log
    scale only when every plotted value is positive and the combined dynamic
    range justifies it.  Unavailable diagnostics keep their reason in
    ``conf.notes``. The panel draws only what is valid.
    """
    axis = ax.twinx()
    lines = []
    curves = (
        ("epsilon_effective", conf.epsilon_effective,
         r"$\epsilon_{\mathrm{eff}}^{3/2}$", "o--", _LINE_COLORS[0]),
        ("gamma_c", conf.gamma_c, r"$\Gamma_c$", "s-", _LINE_COLORS[3]),
    )
    values: list[np.ndarray] = []
    for name, profile, label, style, color in curves:
        if conf.validity[name]:
            lines.append(axis.plot(
                conf.surfaces[name], profile, style, color=color,
                markersize=4.0, label=label)[0])
            values.append(profile)
    if lines:
        stacked = np.concatenate(values)
        if np.all(stacked > 0.0) and (
                float(stacked.max()) > 100.0 * float(stacked.min())):
            axis.set_yscale("log")
        axis.set_ylabel(
            r"$\epsilon_{\mathrm{eff}}^{3/2}$, $\Gamma_c$",
            color=_LINE_COLORS[0])
        axis.tick_params(axis="y", colors=_LINE_COLORS[0])
    else:
        axis.set_yticks([])
        axis.text(
            0.5, 0.5, "confinement diagnostics unavailable",
            ha="center", va="center", transform=axis.transAxes, fontsize=11)
    return axis, lines


def _boozer_surface_modB(booz: dict[str, Any], k: int, theta: np.ndarray, zeta: np.ndarray) -> np.ndarray:
    """Boozer ``|B|(theta_B, zeta_B)`` on computed surface ``k``."""
    bmns = None if booz["bmns_b"] is None else booz["bmns_b"][k]
    return _eval_modes(booz["bmnc_b"][k], bmns, booz["xm_b"], booz["xn_b"], theta, zeta)


def _booz_on_grid(booz: dict[str, Any], s_new: np.ndarray) -> dict[str, Any]:
    """Resample the Boozer spectra onto ``s_new`` with cubic splines.

    ``B_mn`` scales as ``s^(m/2)`` near the axis, so each harmonic is
    interpolated as ``B_mn / sqrt(s)^m``, a smooth function of ``sqrt(s)``;
    the profiles ``iota``, ``G``, ``I`` and the range of ``|B|`` are
    interpolated in ``s``.
    """
    from scipy.interpolate import CubicSpline

    s_old = np.asarray(booz["s_b"], dtype=float)
    x_old, x_new = np.sqrt(s_old), np.sqrt(s_new)
    scale_old = x_old[:, None] ** np.asarray(booz["xm_b"])
    scale_new = x_new[:, None] ** np.asarray(booz["xm_b"])

    def spline(values, x, x_to, scale=None):
        flat = np.asarray(values, dtype=float)
        flat = flat / scale if scale is not None else flat
        out = CubicSpline(x, flat, axis=0)(x_to)
        return out * scale_new if scale is not None else out

    resampled: dict[str, Any] = {key: spline(booz[key], x_old, x_new, scale_old if key[:4] == "bmnc" or key[:4] == "bmns" else None)
                 for key in ("bmnc_b", "iota_b", "G_b", "I_b", "b_min", "b_max") if key in booz}
    resampled["bmns_b"] = None if booz["bmns_b"] is None else spline(
        booz["bmns_b"], x_old, x_new, scale_old)
    return {**booz, **resampled, "s_b": np.asarray(s_new, dtype=float)}


def _well_periods(booz: dict[str, Any]) -> int:
    """Field periods a line must run to hold two periods of the main ripple.

    The leading harmonic of ``|B|`` (``m``, ``n``) oscillates along a field
    line as ``cos((m iota - n) zeta)``; a quasi-axisymmetric field with small
    ``iota`` needs many field periods per well, a quasi-isodynamic one few.
    """
    amplitude = np.hypot(np.asarray(booz["bmnc_b"]), 0.0 if booz["bmns_b"] is None else booz["bmns_b"])
    amplitude = np.median(amplitude, axis=0)
    amplitude[(np.asarray(booz["xm_b"]) == 0) & (np.asarray(booz["xn_b"]) == 0)] = 0.0
    lead = int(np.argmax(amplitude))
    iota = np.asarray(booz["iota_b"], dtype=float)
    rate = np.min(np.abs(booz["xm_b"][lead] * iota - booz["xn_b"][lead]))
    well = 2.0 * np.pi / max(float(rate), 0.05)
    iota_typical = max(float(np.median(np.abs(iota))), 0.2)
    transit = 2.0 * np.pi * (1.0 + 1.0 / iota_typical) * 1.2
    return int(min(60, max(2, np.ceil(int(booz["nfp"]) * max(2.5 * well, transit) / (2.0 * np.pi)))))


def _branch_outliers(values: np.ndarray, *, tolerance: float = 6.0, jump: float = 5.0) -> np.ndarray:
    """Flag samples of a ``(surface, alpha)`` map on a branch jump.

    Wells appear and disappear as the pitch crosses a local maximum, so ``J``
    of the selected well jumps between branches. A sample is flagged when it
    differs from the median of its 3 x 3 neighbourhood (periodic in ``alpha``)
    by more than ``tolerance`` times the scale estimated from the median
    absolute deviation,
    or when a step to a neighbour exceeds ``jump`` times the 90th percentile
    of the steps in that direction (in ``alpha`` or in ``s``). Both limits are
    floored at 3 % of the 2nd-to-98th percentile span so smooth maps stay visible.
    """
    padded = np.pad(values, ((1, 1), (0, 0)), constant_values=np.nan)
    stack = np.stack([np.roll(padded, shift, axis=1)[row:row + values.shape[0]]
                      for row in range(3) for shift in (-1, 0, 1)])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        residual = values - np.nanmedian(stack, axis=0)
        residual[[0, -1]] = 0.0  # one-sided neighbourhoods see the gradient as an offset
        low, high = np.nanpercentile(values, [2.0, 98.0])
        floor = 0.03 * (high - low)
        flagged = np.abs(residual) > max(tolerance * 1.4826 * np.nanmedian(np.abs(residual)), floor)
        around = np.abs(values - np.roll(values, -1, axis=1))
        radial = np.abs(np.diff(values, axis=0))
        # Each direction against its own steps: a map that is flat in alpha
        # still has steep radial gradients that are not branch jumps.
        around = around > max(jump * np.nanpercentile(around, 90.0), floor)
        radial = radial > max(jump * np.nanpercentile(radial, 90.0), floor)
        flagged |= around | np.roll(around, 1, axis=1)
        flagged[:-1] |= radial
        flagged[1:] |= radial
    return flagged


def _j_invariant_map(
    booz: dict[str, Any],
    *,
    pitch: float | None = None,
    pitch_fraction: float = 0.25,
    nalpha: int = 72,
    nsurf: int = 33,
    points_per_period: int = 96,
    quadrature_order: int = 32,
) -> dict[str, Any]:
    """Second adiabatic invariant ``J(alpha, s)`` at one physical pitch.

    The polar presentation and pitch convention follow Fig. 10 of Rodríguez,
    Helander & Goodman, J. Plasma Phys. 90, 905900212 (2024): on each surface,
    the same physical ``lambda`` must be followed radially to diagnose
    ``partial J / partial psi``. By default, we choose ``1/lambda`` inside the
    trapping interval common to every plotted surface; ``pitch`` can instead
    select the physical ``lambda`` used by an optimization. Omnigenity makes ``J``
    independent of ``alpha``, so its contours in ``x=s*cos(alpha)``,
    ``y=s*sin(alpha)`` become concentric circles; maximum-J makes
    ``J`` decrease radially. ``J`` is normalized to ``J/(v R0)`` and the
    bounce integrals reuse the differentiable sine-mapped Gauss-Legendre
    kernel of :func:`vmex.core.bounce.bounce_action`, also used by DESC.

    The Boozer spectra of the transformed surfaces are resampled onto
    ``nsurf`` surfaces (``None`` keeps the transformed ones) and every field
    line runs long enough to hold two periods of the leading harmonic. On a
    line, ``J`` is that of the first well whose action is at least a fifth of the
    line's largest, which drops shallow ripple wells; samples that jump away
    from their neighbours (a well born or lost between neighbouring lines) are
    set to NaN, so the map is masked where its value is ambiguous.
    """
    from . import bounce

    bmnc_b = booz["bmnc_b"]
    nfp = int(booz["nfp"])

    # A surface-local normalized pitch changes the physical particle while
    # moving radially and cannot diagnose maximum-J. Select one physical pitch
    # from the overlap of every surface's trapping interval instead.
    theta = np.linspace(0.0, 2.0 * np.pi, 61)
    zeta = np.linspace(0.0, 2.0 * np.pi / nfp, 61)
    b_all = np.stack([_boozer_surface_modB(booz, k, theta, zeta) for k in range(bmnc_b.shape[0])])
    b_min = b_all.min(axis=(1, 2)); b_max = b_all.max(axis=(1, 2))
    if (not np.all(np.isfinite(b_min)) or not np.all(np.isfinite(b_max))
            or np.any(b_min <= 0.0) or np.any(b_max <= b_min)):
        raise ValueError("Boozer |B| range is degenerate; cannot choose a pitch")
    common_min, common_max = float(np.max(b_min)), float(np.min(b_max))
    if not common_max > common_min:
        raise ValueError("Boozer surfaces have no common trapped-particle pitch")
    if pitch is None:
        b_star = common_min + float(pitch_fraction) * (common_max - common_min)
        pitch_array = np.array([1.0 / b_star])
    else:
        pitch_array = np.array([float(pitch)])
        if not np.isfinite(pitch_array[0]) or pitch_array[0] <= 0.0:
            raise ValueError("pitch must be finite and positive")
        b_star = 1.0 / pitch_array[0]
        if not np.any((b_min < b_star) & (b_star < b_max)):
            raise ValueError("pitch is not trapped on any plotted Boozer surface")

    s_old = np.asarray(booz["s_b"], dtype=float)
    if nsurf is not None and s_old.size > 3:
        s_new = np.linspace(s_old[0], 1.0, int(nsurf))
        booz = _booz_on_grid({**booz, "b_min": b_min, "b_max": b_max}, s_new)
        b_min, b_max = booz["b_min"], booz["b_max"]
    trapped_surface = (b_min < b_star) & (b_star < b_max)

    num_periods = _well_periods(booz)
    # The interval can contain roughly one well per field period.  An
    # undersized static buffer marks otherwise valid wells as overflow and
    # would make the complete polar map appear empty.
    max_wells = max(8, 2 * num_periods)
    alpha = np.linspace(0.0, 2.0 * np.pi, int(nalpha), endpoint=False)
    trace = _jitted(bounce.bounce_action_from_boozer, "nfp", "points_per_period",
                    "num_periods", "max_wells", "quadrature_order")
    out = trace(
        bmnc_b=np.asarray(booz["bmnc_b"]), xm_b=booz["xm_b"], xn_b=booz["xn_b"],
        iota_b=np.asarray(booz["iota_b"]), G_b=np.asarray(booz["G_b"]), I_b=np.asarray(booz["I_b"]),
        nfp=nfp, alpha=alpha, pitch=pitch_array,
        points_per_period=int(points_per_period), num_periods=num_periods,
        max_wells=max_wells,
        bmns_b=None if booz["bmns_b"] is None else np.asarray(booz["bmns_b"]),
        quadrature_order=int(quadrature_order), drift_integrands={})
    action = np.asarray(out["action"])[:, :, 0, :]            # (nsurf, nalpha, nwells)
    tau = np.asarray(out["bounce_time"])[:, :, 0, :]
    usable = np.asarray(out["usable_mask"])[:, :, 0, :]
    left = np.where(usable, np.asarray(out["well_left"])[:, :, 0, :], np.inf)
    # Shallow ripple wells carry a few percent of the main well's action, the
    # other wells of a pwO or QI line at least a third: the first well above
    # a fifth of the line's best is the one the line starts in.
    major = usable & (action >= 0.2 * np.max(np.where(usable, action, -np.inf), axis=-1, keepdims=True))
    first = np.argmin(np.where(major, left, np.inf), axis=-1)[..., None]
    found = major.any(axis=-1) & trapped_surface[:, None]
    j_map = np.where(found, np.take_along_axis(action, first, -1)[..., 0], np.nan)
    tau_map = np.where(found, np.take_along_axis(tau, first, -1)[..., 0], np.nan)
    outlier = _branch_outliers(j_map)
    j_map[outlier] = np.nan
    tau_map[outlier] = np.nan
    # Drift surfaces: bounce-centre orbits of the same particles (eq. of
    # motion in vmex.core.maxj.drift_orbits), launched on the trapped surfaces.
    rows = np.flatnonzero(np.all(np.isfinite(j_map) & np.isfinite(tau_map), axis=1))
    orbits = None
    if rows.size >= 4:
        from .maxj import drift_orbits
        # Launch off the axis, where the polar map resolves alpha poorly, and
        # inside the edge, where every drift surface would start lost.
        launch = np.asarray(booz["s_b"])[rows]
        launch = launch[(launch >= 0.2) & (launch <= 0.85)]
        launch = launch[:: max(1, launch.size // 5)]
        orbits = {key: np.asarray(value) for key, value in _jitted(
            drift_orbits, "length", "nsteps", "degree")(
            j_map, tau_map, booz["s_b"], alpha, launch, length=8.0, nsteps=512).items()}
    return {
        "alpha": alpha,
        "s_b": booz["s_b"],
        "j_map": j_map,
        "tau_map": tau_map,
        "orbits": orbits,
        "pitch": float(pitch_array[0]),
        "pitch_inverse": float(b_star),
        "pitch_fraction": float(pitch_fraction),
        "trapped_surface": trapped_surface,
        "b_min": b_min,
        "b_max": b_max,
        "num_periods": num_periods,
        "masked_fraction": float(outlier.sum() / max(1, found.sum())),
    }


_JITTED: dict[Any, Any] = {}


def _jitted(function, *static):
    """One cached ``jax.jit`` per function, so repeated panels never recompile."""
    import jax

    if function not in _JITTED:
        _JITTED[function] = jax.jit(function, static_argnames=static)
    return _JITTED[function]


# ==========================================================================
# Summary figure
# ==========================================================================

_S_LABEL = r"$s = \psi/\psi_b$"


def _profile_panel(ax, x, y, *, xlabel: str, ylabel: str, title: str, color=None) -> None:
    ax.plot(x, y, ".-", color=color or _LINE_COLORS[0])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def _stability_panel(ax, wout, d_r_info: dict[str, Any], *, s_plot_ignore: float):
    """Plot ``DMerc`` and ``D_R`` with physical ``V''(s)`` on the right axis."""
    ns = int(wout.ns)
    s = normalized_flux_nodes(wout.phi, wout.phipf)[0]
    dmerc = np.asarray(wout.DMerc, dtype=float)
    lo = max(2, int(round(s_plot_ignore * ns)))
    sl = slice(lo, ns - 1)
    vacuum = abs(float(getattr(wout, "betatotal", 0.0))) < 1.0e-10
    lines = [ax.plot(
        s[sl], dmerc[sl], marker="o", markersize=3.5, linestyle="-",
        color=_LINE_COLORS[0],
        label=(r"vacuum-limit $D_{Merc}$" if vacuum else r"$D_{Merc}>0$"))[0]]
    finite = dmerc[sl][np.isfinite(dmerc[sl])]
    peak = float(np.max(np.abs(finite))) if finite.size else 1.0
    if d_r_info.get("valid"):
        d_r = np.asarray(d_r_info["d_r"], dtype=float)
        lines.append(ax.plot(
            s[sl], d_r[sl], marker="s", markersize=3.2, linestyle="--",
            color=_LINE_COLORS[1], label=r"$D_R\leq0$")[0])
        finite_r = d_r[sl][np.isfinite(d_r[sl])]
        if finite_r.size:
            peak = max(peak, float(np.max(np.abs(finite_r))))
    else:
        note = d_r_info.get("note", "unavailable")
    peak = max(peak, np.finfo(float).tiny)
    if peak > 30.0:
        ax.set_yscale("symlog", linthresh=max(1.0e-3, 1.0e-3 * peak))
    ax.axhline(0.0, color="0.4", linewidth=0.8, zorder=1)
    ax.set_ylim(-1.05 * peak, 1.05 * peak)
    ax.set_xlabel(_S_LABEL)
    ax.set_ylabel(r"$D_{Merc}$, $D_R$")
    ax.set_xlim(0.0, 1.0)

    well_ax = ax.twinx()
    # V'' needs four surfaces; at NS = 3 the plotted slice is empty anyway.
    s_vpp, vpp = _volume_second_derivative(wout) if ns >= 4 else (s, np.full(ns, np.nan))
    finite_vpp = vpp[sl][np.isfinite(vpp[sl])]
    peak_vpp = max(float(np.max(np.abs(finite_vpp))) if finite_vpp.size else 1.0,
                   np.finfo(float).tiny)
    lines.append(well_ax.plot(
        s_vpp[sl], vpp[sl], marker="^", markersize=3.2, linestyle="-.",
        color=_LINE_COLORS[2], label=r"$V''<0$ well")[0])
    well_ax.axhline(0.0, color="0.4", linewidth=0.8, zorder=1)
    well_ax.set_ylim(-1.05 * peak_vpp, 1.05 * peak_vpp)
    well_ax.set_ylabel(r"$V''(s)$ [m$^3$] (magnetic well)", color=_LINE_COLORS[2])
    well_ax.tick_params(axis="y", colors=_LINE_COLORS[2])
    well_ax.spines["right"].set_color(_LINE_COLORS[2])
    title = r"Mercier, resistive interchange, and $V''(s)$"
    if vacuum:
        title += "\n(vacuum limits are not finite-pressure\nstability certificates)"
    if not d_r_info.get("valid"):
        title += ("\n($D_R$ unavailable for LASYM WOUT)" if "LASYM" in note
                  else "\n$D_R$ unavailable:\n" + textwrap.fill(str(note), width=38))
    ax.set_title(title)
    ax.legend(
        lines, [line.get_label() for line in lines], loc="upper center",
        bbox_to_anchor=(0.5, -0.20), ncol=min(3, len(lines)), borderaxespad=0.0,
        framealpha=1.0, facecolor="white", edgecolor="0.7",
        handlelength=1.8, columnspacing=0.8,
    )
    return well_ax


def _j_map_panel(ax, fig, j_info: dict[str, Any], r_major: float) -> None:
    """Polar map of ``J/(v R0)`` in ``x=s cos(alpha), y=s sin(alpha)``.

    Filled contours show ``J`` with color limits at the 2nd and 98th
    percentiles (end colors extend beyond them) and white lines at every
    second level. Gray marks where no single well is resolved: untrapped
    surfaces and branch jumps (:func:`_branch_outliers`). The dark curves are
    drift surfaces integrated by :func:`vmex.core.maxj.drift_orbits` over
    about one precession turn, solid if they close inside the LCFS and dashed
    red if they reach it. The title gives the
    pitch as ``v_par/v`` where ``|B|`` is smallest.
    """
    length_scale = abs(float(r_major))
    if not np.isfinite(length_scale) or length_scale <= np.finfo(float).tiny:
        length_scale = 1.0
    j_norm = j_info["j_map"] / length_scale
    masked = np.ma.masked_invalid(j_norm)
    if masked.count() < 4 or np.ptp(masked.compressed()) == 0.0:
        ax.text(
            0.5, 0.5, "no trapped-particle wells\nresolved at this pitch",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_title("second adiabatic invariant")
        ax.set_xlabel(r"$s\cos\alpha$")
        ax.set_ylabel(r"$s\sin\alpha$")
        return
    alpha = np.concatenate([j_info["alpha"], j_info["alpha"][:1] + 2.0 * np.pi])
    periodic = np.ma.concatenate([masked, masked[:, :1]], axis=1)
    alpha2d, s2d = np.meshgrid(alpha, j_info["s_b"])
    x, y = s2d * np.cos(alpha2d), s2d * np.sin(alpha2d)
    # Color limits from percentiles: a few extreme wells never wash out
    # the map. Values outside the limits keep the end colors (extend arrows).
    low, high = np.percentile(masked.compressed(), [2.0, 98.0])
    if not high > low:
        low, high = float(masked.min()), float(masked.max())
    levels = np.linspace(low, high, 15)
    filled = ax.contourf(x, y, periodic, levels=levels, cmap=_CMAP_J, extend="both")
    ax.contour(x, y, periodic, levels=levels[::2], colors="white", linewidths=0.8, alpha=0.7)
    fig.colorbar(filled, ax=ax, pad=0.02, ticks=levels[::2],
                 label=r"second adiabatic invariant $J\,/\,(v R_0)$")
    from matplotlib import patheffects
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Patch
    halo = [patheffects.withStroke(linewidth=3.4, foreground="white")]
    circle = ax.add_patch(Circle((0.0, 0.0), 1.0, fill=False, color="0.15", linewidth=2.8))
    # Drift surfaces: black if the orbit closes inside the LCFS, red if lost.
    orbits = j_info.get("orbits")
    handles, labels = [], []
    # Gray under the filled map shows through the axis hole and wherever J is masked.
    ax.add_patch(Circle((0.0, 0.0), 1.0, facecolor="0.88", edgecolor="none", zorder=0))
    if np.ma.getmaskarray(masked).any():
        handles.append(Patch(facecolor="0.88", edgecolor="0.5"))
        labels.append("no single well resolved")
    for s_orbit, a_orbit in zip(*(orbits["s"], orbits["alpha"])) if orbits else ():
        outside = np.abs(s_orbit) >= 1.0
        lost = bool(outside.any())
        turned = np.abs(a_orbit - a_orbit[0]) >= 2.0 * np.pi
        # Stop at the LCFS, or after one loop of a closed drift surface.
        end = int(np.argmax(outside)) + 2 if lost else (
            int(np.argmax(turned)) + 2 if turned.any() else s_orbit.size)
        color = "#c0392b" if lost else "black"
        ax.plot(s_orbit[:end] * np.cos(a_orbit[:end]), s_orbit[:end] * np.sin(a_orbit[:end]),
                color=color, linewidth=1.8, linestyle="--" if lost else "-",
                clip_path=circle, path_effects=halo)
    if orbits:
        lost = np.any(np.abs(orbits["s"]) >= 1.0, axis=-1)
        handles.insert(0, (Line2D([], [], color="black", linewidth=1.6),
                           Line2D([], [], color="#c0392b", linewidth=1.6, linestyle="--")))
        labels.insert(0, f"drift surfaces: confined ({int((~lost).sum())}) / lost ({int(lost.sum())})")
    if handles:
        ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.12), framealpha=1.0,
                  edgecolor="0.7", handler_map={tuple: HandlerTuple(ndivide=None)})
    radius = 1.08
    ax.set_xlim(-radius, radius); ax.set_ylim(-radius, radius)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    ax.set_xlabel(r"$s\,\cos\alpha$"); ax.set_ylabel(r"$s\,\sin\alpha$")
    # v_par/v at the deepest point of |B|: 0 is the most deeply trapped
    # particle, sqrt(1 - Bmin/Bmax) the barely trapped one.
    b_min = float(np.nanmin(j_info["b_min"]))
    xi = np.sqrt(max(0.0, 1.0 - b_min / j_info["pitch_inverse"]))
    ax.set_title("second adiabatic invariant and drift surfaces\n"
                 rf"trapped particles with $v_\parallel/v={xi:.2f}$ at $B_{{\min}}$")


def _boozer_modB_panel(ax, fig, booz: dict[str, Any], k: int, *, title: str) -> None:
    """Non-filled ``|B|`` contours in Boozer angles with one field line."""
    nfp = int(booz["nfp"])
    theta = np.linspace(0.0, 2.0 * np.pi, 121)
    zeta = np.linspace(0.0, 2.0 * np.pi / nfp, 181)
    B = _boozer_surface_modB(booz, k, theta, zeta)
    zeta2d, theta2d = np.meshgrid(zeta, theta)
    cs = ax.contour(zeta2d, theta2d, B, levels=21, cmap=_CMAP_MODB, linewidths=1.1)
    fig.colorbar(cs, ax=ax, pad=0.02, label=r"$|B|$ [T]")
    iota_k = float(booz["iota_b"][k])
    line_theta = np.mod(iota_k * zeta, 2.0 * np.pi)
    # NaN-out the wrap discontinuities so the mod jump draws no vertical bar.
    jump = np.abs(np.diff(line_theta)) > np.pi
    line_theta[1:][jump] = np.nan
    ax.plot(
        zeta, line_theta, color="black", linewidth=1.6,
        linestyle="--", label=rf"field line ($\iota = {iota_k:.2f}$)",
    )
    ax.set_xlim(0.0, 2.0 * np.pi / nfp)
    ax.set_ylim(0.0, 2.0 * np.pi)
    _pi_ticks(ax, "y")
    ax.set_xlabel(r"Boozer toroidal angle $\zeta_B$")
    ax.set_ylabel(r"Boozer poloidal angle $\theta_B$")
    ax.set_title(title)
    # The wrapped field line hugs the bottom-left for positive iota and the
    # top for negative iota; park the legend in the opposite corner.
    ax.legend(loc="upper left" if iota_k >= 0.0 else "lower left", framealpha=0.85)


def _fmt_compact(value: float) -> str:
    """Compact scientific format: 0 stays ``0``, exponents lose zero padding."""
    if not np.isfinite(value):
        return "unavailable"
    if value == 0.0:
        return "0"
    text = f"{value:.2e}"
    mantissa, exponent = text.split("e")
    return f"{mantissa}e{int(exponent)}"


def _relative_force_error_profile(wout) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``rho``, ``<|F|>_s / <|grad(B^2/2mu0)|>_V`` and its ``V`` average.

    ``F = J x B - grad p`` and ``grad(B^2/2mu0)`` are rebuilt from the WOUT
    tables on the interior full-mesh surfaces: ``mu0 sqrt(g) J^u, J^v`` from
    radial differences of the half-mesh ``B_u, B_v`` and angular derivatives
    of ``B_s``, the helical part from ``d_u B_v - d_v B_u``, and the metric
    from ``R, Z`` with centred radial differences.  Each surface average is
    divided by the ``|sqrt(g)|``-weighted average of ``|grad(B^2/2mu0)|``
    over ``V: 0.1 <= s <= 0.99``, which is DESC's ``|F|_normalized`` and the
    window ``magnetic_relative_force_error`` of
    :class:`~vmex.core.strong_force.ForceErrorNormalizations`.  WOUT's
    ``equif`` (``postprocess.force_balance``) is bounded by 1 and equals 1 on
    every surface of a currentless vacuum, so it is not plotted.
    """
    ns = int(wout.ns)
    if ns < 4:
        return np.empty(0), np.empty(0), float("nan")
    lasym, nfp, ohs = bool(getattr(wout, "lasym", False)), int(wout.nfp), float(ns - 1)

    def table(name, partner=False):  # lasym parity partners are None when symmetric
        value = getattr(wout, name, None) if lasym or not partner else None
        return None if value is None else np.asarray(value, dtype=float)

    xm, xn, xm_nyq, xn_nyq = (table(name) for name in ("xm", "xn", "xm_nyq", "xn_nyq"))
    ntheta = int(min(128, max(32, 2 * (int(xm_nyq.max()) + 1))))
    n_max = int(np.max(np.abs(xn_nyq))) // nfp
    nzeta = 1 if n_max == 0 else int(min(128, max(16, 2 * (n_max + 1))))
    theta = 2.0 * np.pi * np.arange(ntheta) / ntheta
    zeta = 2.0 * np.pi * np.arange(nzeta) / (nzeta * nfp)

    def modes(cos, sin, m, n, **derivative):
        return _eval_modes(cos, sin, m, n, theta, zeta, **derivative)

    def nyquist(name, **derivative):
        return modes(table(name + "mnc"), table(name + "mns", True), xm_nyq, xn_nyq, **derivative)

    def mid(a):  # half-mesh rows j, j + 1 -> full-mesh row j
        return 0.5 * (a[2:] + a[1:-1])

    def diff(a):
        return ohs * (a[2:] - a[1:-1])

    def centred(a):
        return None if a is None else 0.5 * ohs * (a[2:] - a[:-2])

    bsupu, bsupv = mid(nyquist("bsupu")), mid(nyquist("bsupv"))
    bsubu, bsubv = nyquist("bsubu"), nyquist("bsubv")
    bsubs_cos, bsubs_sin = table("bsubsmnc", True), table("bsubsmns")
    bsubs_u = modes(bsubs_cos, bsubs_sin, xm_nyq, xn_nyq, dtheta=1)[1:-1]
    bsubs_v = modes(bsubs_cos, bsubs_sin, xm_nyq, xn_nyq, dphi=1)[1:-1]
    helical = mid(nyquist("bsubv", dtheta=1) - nyquist("bsubu", dphi=1))
    force_s = ((bsubs_v - diff(bsubv)) * bsupv - (diff(bsubu) - bsubs_u) * bsupu) / _MU0
    force_s = force_s - diff(np.asarray(wout.pres, dtype=float))[:, None, None]
    modb = nyquist("b")
    gradient = (diff(modb**2), mid(2.0 * modb * nyquist("b", dtheta=1)), mid(2.0 * modb * nyquist("b", dphi=1)))

    rmnc, rmns, zmnc, zmns = table("rmnc"), table("rmns", True), table("zmnc", True), table("zmns")
    radius = modes(rmnc, rmns, xm, xn)[1:-1]
    e_s = np.stack([modes(centred(rmnc), centred(rmns), xm, xn), np.zeros_like(radius),
                    modes(centred(zmnc), centred(zmns), xm, xn)], axis=-1)
    e_u = np.stack([modes(rmnc, rmns, xm, xn, dtheta=1)[1:-1], np.zeros_like(radius),
                    modes(zmnc, zmns, xm, xn, dtheta=1)[1:-1]], axis=-1)
    e_v = np.stack([modes(rmnc, rmns, xm, xn, dphi=1)[1:-1], radius,
                    modes(zmnc, zmns, xm, xn, dphi=1)[1:-1]], axis=-1)
    # sqrt(g) grad(s, u, v) = (e_u x e_v, e_v x e_s, e_s x e_u): weighting by
    # |sqrt(g)| turns each covariant vector into a norm without dividing.
    basis = (np.cross(e_u, e_v), np.cross(e_v, e_s), np.cross(e_s, e_u))
    volume = np.abs(np.einsum("...i,...i->...", e_s, basis[0]))

    def weighted_norm(components):
        return np.linalg.norm(sum(c[..., None] * b for c, b in zip(components, basis)), axis=-1)

    force = weighted_norm((force_s, -helical * bsupv / _MU0, helical * bsupu / _MU0))
    s = normalized_flux_nodes(wout.phi, wout.phipf)[0][1:-1]
    window = (s >= 0.1) & (s <= 0.99)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = weighted_norm(gradient)[window].sum() / (2.0 * _MU0 * volume[window].sum())
        profile = force.sum(axis=(1, 2)) / volume.sum(axis=(1, 2)) / scale
        average = force[window].sum() / volume[window].sum() / scale
    finite = np.isfinite(profile)
    return np.sqrt(s)[finite], profile[finite], float(average)


def _relative_force_error_panel(ax, wout) -> float:
    """Draw the normalized force-error profile and return its ``V`` average."""
    rho, error, average = _relative_force_error_profile(wout)
    positive = error[error > 0.0]
    floor = max(
        float(np.min(positive)) * 0.1 if positive.size else 1.0e-16,
        np.finfo(float).tiny,
    )
    if error.size:
        ax.semilogy(rho, np.maximum(error, floor), ".-", color=_LINE_COLORS[0],
                    label="force error")
        if positive.size and np.min(positive) > np.max(positive) / 10.0:
            from matplotlib.ticker import MaxNLocator, NullLocator, ScalarFormatter

            # One formatter owns the narrow-range offset; separate major and
            # minor offsets would label the same logarithmic axis differently.
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=True))
    else:
        ax.text(0.5, 0.5, "force error unavailable", ha="center", va="center",
                transform=ax.transAxes)
        average = float("nan")
    ax.set_xlabel(
        r"normalized radius $\rho=\sqrt{s}$,  $s=\psi/\psi_B$"
    )
    ax.set_ylabel(
        "normalized force error\n"
        r"$\langle|\mathbf{J}\!\times\!\mathbf{B}-\nabla p|\rangle_s\,/\,"
        r"\langle|\nabla(B^2/2\mu_0)|\rangle_{0.1\leq s\leq 0.99}$"
    )
    ax.set_title("force balance")
    ax.set_xlim(0.0, 1.0)
    return average


def _scalar_card_panel(ax, wout) -> None:
    """Equilibrium scalar card (threed1-style global quantities)."""
    ax.set_axis_off()
    iotaf = np.asarray(wout.iotaf, dtype=float)
    force_error = _relative_force_error_profile(wout)[2]
    rows = [
        ("field periods", f"{int(wout.nfp)}"),
        ("resolution", f"ns={int(wout.ns)}, mpol={int(wout.mpol)}, ntor={int(wout.ntor)}"),
        ("aspect ratio", f"{float(wout.aspect):.3f}"),
        (r"$R_0$ / $a$ [m]", f"{float(wout.Rmajor_p):.3f} / {float(wout.Aminor_p):.3f}"),
        (r"volume [m$^3$]", f"{float(wout.volume_p):.3f}"),
        (r"$\langle |B| \rangle$ [T]", f"{float(wout.volavgB):.3f}"),
        (r"$\beta$ total", _fmt_compact(float(wout.betatotal))),
        (r"$\beta$ pol / tor", f"{_fmt_compact(float(wout.betapol))} / {_fmt_compact(float(wout.betator))}"),
        (r"$I_{tor}$ [A]", _fmt_compact(float(wout.ctor))),
        (r"$\iota$ axis / edge", f"{float(iotaf[0]):.4f} / {float(iotaf[-1]):.4f}"),
        (r"$\langle|F|\rangle/\langle|\nabla B^2/2\mu_0|\rangle$", _fmt_compact(force_error)),
        ("asymmetric", "yes" if bool(getattr(wout, "lasym", False)) else "no"),
    ]
    ax.text(
        0.0, 0.99, "equilibrium summary", transform=ax.transAxes,
        fontsize=12.0, fontweight="bold", va="top",
    )
    step = 0.86 / max(len(rows) - 1, 1)
    for i, (key, value) in enumerate(rows):
        y = 0.88 - step * i
        ax.text(0.0, y, key, transform=ax.transAxes, fontsize=11.0, va="top", color="0.25")
        ax.text(0.46, y, value, transform=ax.transAxes, fontsize=11.0, va="top")


def _boundary_3d_panel(ax, wout, *, ntheta: int, nzeta: int):
    """Draw a smooth jet-mapped LCFS on an existing 3-D axis."""
    import matplotlib
    from matplotlib import cm
    from matplotlib.colors import Normalize
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    class Surface(Poly3DCollection):
        """Reuse unchanged projections during layout and rendering."""

        # Match NumPy's summation order and positive-zero identity for quads.
        _zsort_functions = dict(
            Poly3DCollection._zsort_functions,
            average=lambda z, axis=None: (z[0] + z[1] + z[2] + z[3] + 0.0) * 0.25
            if axis is None and type(z) is np.ndarray and z.shape == (4,) and z.dtype == np.float64
            else np.average(z, axis=axis))

        def do_3d_projection(self):
            cached = getattr(self, "_projection_cache", None)
            if not self.stale and cached is not None and np.array_equal(self.axes.M, cached[0]):
                return cached[1]
            depth = super().do_3d_projection()
            self._projection_cache = self.axes.M.copy(), depth
            return depth

    cmap = matplotlib.colormaps[_CMAP_3D]
    theta = np.linspace(0.0, 2.0 * np.pi, int(ntheta))
    phi = np.linspace(0.0, 2.0 * np.pi, int(nzeta))
    R, Z = surface_rz(wout, s_index=int(wout.ns) - 1, theta=theta, phi=phi)
    B = surface_modB(wout, s_index=int(wout.ns) - 1, theta=theta, phi=phi)
    phi2d = np.meshgrid(phi, theta)[0]
    X, Y = R * np.cos(phi2d), R * np.sin(phi2d)
    norm = Normalize(float(B.min()), float(B.max()))
    points = np.stack((X, Y, Z), axis=-1)
    if np.isfinite(points).all():
        vertices = np.stack((points[:-1, :-1], points[:-1, 1:],
                             points[1:, 1:], points[1:, :-1]), axis=-2)
        colors = cmap(norm(B[:-1, :-1])).reshape(-1, 4)
        ax.add_collection3d(Surface(
            vertices.reshape(-1, 4, 3), facecolors=colors, edgecolors=colors,
            antialiased=False, linewidth=0.0))
    else:
        ax.plot_surface(X, Y, Z, facecolors=cmap(norm(B)), rstride=1, cstride=1,
                        antialiased=False, linewidth=0.0, shade=False)
    scale = 0.7 * max(np.abs(X).max(), np.abs(Y).max())
    ax.auto_scale_xyz([-scale, scale], [-scale, scale], [-scale, scale])
    ax.set_box_aspect([1, 1, 1]); ax.set_axis_off()
    return cm.ScalarMappable(cmap=cmap, norm=norm)


def _summary_figure(
    wout, *, s_plot_ignore: float = 0.2, j_pitch: float | None = None,
):
    """Build the 3x3 summary figure; returns ``(fig, meta)`` for inspection."""
    plt = _import_matplotlib()
    wout, _ = _as_wout(wout)
    s = normalized_flux_nodes(wout.phi, wout.phipf)[0]
    meta: dict[str, Any] = {}

    with _rc_context():
        fig = plt.figure(figsize=(15.0, 11.5), layout="constrained")
        grid = fig.add_gridspec(3, 3)
        axes = np.empty((3, 3), dtype=object)
        for row in range(3):
            for column in range(3):
                projection = "3d" if (row, column) == (1, 1) else None
                axes[row, column] = fig.add_subplot(grid[row, column], projection=projection)

        # The one Boozer transform behind the J map, the |B| panels, and the
        # effective ripple of the confinement panel — run once, up front.
        booz_note = ""
        try:
            booz = _boozer_summary_data(wout)
        except Exception as exc:  # noqa: BLE001 - summary stays usable without booz
            booz = None
            booz_note = f"Boozer transform unavailable:\n{type(exc).__name__}"

        # 1. rotational transform.
        _profile_panel(
            axes[0, 0], s, np.asarray(wout.iotaf, dtype=float),
            xlabel=_S_LABEL, ylabel=r"$\iota$", title="rotational transform",
        )

        # 2. pressure (left) with the confinement diagnostics eps_eff^{3/2}
        # and Gamma_c sharing the dimensionless right axis.
        _profile_panel(
            axes[0, 1], s, 1.0e-3 * np.asarray(wout.presf, dtype=float),
            xlabel=_S_LABEL, ylabel=r"$p$ [kPa]", title="pressure and confinement",
            color=_LINE_COLORS[1],
        )
        axes[0, 1].lines[0].set_label(r"$p$")
        conf = confinement_summary(wout, booz, booz_note=booz_note)
        meta["confinement"] = conf
        confinement_axis, conf_lines = _confinement_panel(axes[0, 1], conf)
        meta["confinement_axis"] = confinement_axis
        legend_lines = [axes[0, 1].lines[0], *conf_lines]
        axes[0, 1].legend(
            legend_lines, [line.get_label() for line in legend_lines],
            loc="best", fontsize=11,
        )

        # Force error normalized by the magnetic pressure gradient (DESC),
        # with the equilibrium's total <J.B> (all current, not only bootstrap)
        # against the same rho on its right axis.
        meta["force_error"] = _relative_force_error_panel(axes[0, 2], wout)
        current_axis = axes[0, 2].twinx(); meta["current_axis"] = current_axis
        current_line = current_axis.plot(
            np.sqrt(s), 1.0e-3 * np.asarray(wout.jdotb, dtype=float), "-",
            color=_LINE_COLORS[2], label=r"$\langle\mathbf{J}\cdot\mathbf{B}\rangle$",
        )[0]
        current_axis.set_ylabel(
            r"$\langle \mathbf{J}\cdot\mathbf{B} \rangle$ [kA T/m$^2$]",
            color=_LINE_COLORS[2],
        )
        current_axis.tick_params(axis="y", colors=_LINE_COLORS[2])
        axes[0, 2].legend(
            handles=[*axes[0, 2].lines, current_line], loc="best", fontsize=11)

        # Stability profiles share one panel; right-axis color identifies W.
        d_r_info = _glasser_d_r_from_wout(wout)
        meta["d_r"] = d_r_info
        meta["well_axis"] = _stability_panel(
            axes[1, 0], wout, d_r_info, s_plot_ignore=s_plot_ignore)

        # The summary includes the LCFS overview; --plot also writes it alone.
        summary_nzeta = min(480, max(240, 80 * int(wout.nfp)))
        boundary_map = _boundary_3d_panel(
            axes[1, 1], wout, ntheta=120, nzeta=summary_nzeta)
        axes[1, 1].set_title("3-D plasma boundary")
        fig.colorbar(
            boundary_map, ax=axes[1, 1], pad=0.0, fraction=0.045,
            shrink=0.72, label=r"$|B|$ [T]",
        )

        # 2 + 4. Boozer-based panels: J(alpha, s) map and |B| contours.
        if booz is not None:
            try:
                j_info = _j_invariant_map(booz, pitch=j_pitch)
                meta["j_map"] = j_info
                _j_map_panel(axes[1, 2], fig, j_info, float(wout.Rmajor_p))
            except Exception as exc:  # noqa: BLE001
                axes[1, 2].text(
                    0.5, 0.5, f"J map unavailable:\n{type(exc).__name__}",
                    ha="center", va="center", transform=axes[1, 2].transAxes,
                )
                axes[1, 2].set_title("second adiabatic invariant")
                axes[1, 2].set_xlabel(r"$s\cos\alpha$")
                axes[1, 2].set_ylabel(r"$s\sin\alpha$")
                axes[1, 2].set_aspect("equal", adjustable="box")
            s_mid = float(booz["s_b"][booz["index_mid"]])
            _boozer_modB_panel(
                axes[2, 1], fig, booz, booz["index_mid"],
                title=rf"$|B|$ in Boozer angles, $s = {s_mid:.2f}$",
            )
            _boozer_modB_panel(
                axes[2, 2], fig, booz, booz["index_lcfs"],
                title=r"$|B|$ in Boozer angles, LCFS",
            )
            meta["booz"] = booz
        else:
            axes[1, 2].text(
                0.5, 0.5, booz_note, ha="center", va="center", transform=axes[1, 2].transAxes)
            axes[1, 2].set_title("second adiabatic invariant")
            axes[1, 2].set_xlabel(r"$s\cos\alpha$"); axes[1, 2].set_ylabel(r"$s\sin\alpha$")
            axes[1, 2].set_aspect("equal", adjustable="box")
            for ax, title in (
                (axes[2, 1], r"$|B|$ in Boozer angles, $s = 0.5$"),
                (axes[2, 2], r"$|B|$ in Boozer angles, LCFS"),
            ):
                ax.text(0.5, 0.5, booz_note, ha="center", va="center", transform=ax.transAxes)
                ax.set_title(title)
                ax.set_xlabel(r"Boozer toroidal angle $\zeta_B$")
                ax.set_ylabel(r"Boozer poloidal angle $\theta_B$")

        # 6. equilibrium scalar card (threed1-style global quantities).
        _scalar_card_panel(axes[2, 0], wout)

        meta["axes"] = {
            "iota": axes[0, 0], "profiles": axes[0, 1], "force_balance": axes[0, 2],
            "stability": axes[1, 0], "boundary_3d": axes[1, 1], "j_invariant": axes[1, 2],
            "card": axes[2, 0], "boozer_mid": axes[2, 1], "boozer_lcfs": axes[2, 2],
        }
    return fig, meta


def plot_summary(
    wout, out_path: str | Path, *, s_plot_ignore: float = 0.2,
    j_pitch: float | None = None,
) -> Path:
    """Write the 3x3 publication summary figure of one equilibrium.

    The panels, row by row on a 15.0 by 11.5 inch canvas:

    1. rotational transform ``iota`` (full mesh, dimensionless) against
       ``s = psi/psi_edge``;
    2. pressure ``presf`` in kPa, with the dimensionless confinement
       diagnostics ``eps_eff^(3/2)`` and ``Gamma_c`` sharing one right axis
       (see :func:`confinement_summary`; an unavailable diagnostic is named,
       never drawn as zero);
    3. force error against ``rho = sqrt(s)`` on a log axis: the surface
       average of ``|J x B - grad p|`` over the volume average of
       ``|grad(B^2/2mu0)|`` on ``0.1 <= s <= 0.99`` (DESC's normalization;
       the scalar card gives the volume average), on interior surfaces,
       with the flux-surface-averaged parallel current ``<J.B>`` (the
       equilibrium's total, not a bootstrap model) in
       kA T m^-2 on a coloured right axis;
    4. Mercier ``DMerc`` and the Glasser-Greene-Johnson ``D_R`` against ``s``,
       with the physical ``d2V/ds2`` on the right axis;
    5. the 3-D last closed flux surface coloured by ``|B|`` in T;
    6. the second adiabatic invariant as a polar map of ``J/(v R0)`` in
       ``x = s cos(alpha)``, ``y = s sin(alpha)``, concentric contours mean
       omnigenity, contours shrinking outward mean maximum-J;
    7. a scalar card of threed1-style global quantities;
    8. and 9. ``|B|`` line contours in Boozer angles at mid radius and on the
       LCFS.

    One Boozer transform (``booz_xform_jax``, in process) feeds panels 6, 8, 9
    and the effective ripple of panel 2, so ``vmex --plot`` needs no separate
    ``--booz`` pass.  If that transform or the ``J`` map fails, the affected
    panel carries the reason as text and the rest of the figure is still
    written. This function does not raise for a missing diagnostic.

    Parameters
    ----------
    wout:
        Path to a ``wout_*.nc`` or a :class:`~vmex.core.wout.WoutData`.
    out_path:
        Destination image file.
    s_plot_ignore:
        Fraction of the radial grid to drop near the axis in the stability
        panel, where the Mercier terms diverge; the panel starts at row
        ``max(2, round(s_plot_ignore * ns))`` and always drops the last row.
        It affects only panel 4.
    j_pitch:
        Physical pitch ``lambda = 1/B*`` in T^-1 for the ``J`` map.  Following
        one physical ``lambda`` radially is what makes ``dJ/dpsi`` meaningful,
        so pass the pitch an optimization targeted to certify it at the same
        value.  By default a ``B*`` a quarter of the way into the trapping band common to
        every plotted surface is chosen automatically.

    Returns
    -------
    The written ``out_path`` as a :class:`~pathlib.Path`.  Saved at 200 dpi on
    the Agg backend and closed; nothing is displayed.
    """
    plt = _import_matplotlib()
    fig, _meta = _summary_figure(wout, s_plot_ignore=s_plot_ignore, j_pitch=j_pitch)
    out_path = Path(out_path)
    _save_figure(fig, out_path, dpi=_DPI)
    plt.close(fig)
    return out_path


def plot_stability(
    wout, out_path: str | Path, *, beta_max: float | None = None,
    s_plot_ignore: float = 0.2,
) -> Path:
    """Write the two-panel Mercier and pressure-margin stability figure.

    Left panel: the WOUT Mercier decomposition against ``s = psi/psi_edge``.
    It shows the total ``DMerc`` in black plus its four contributions ``DShear``,
    ``DWell``, ``DCurr``, ``DGeod``, with a zero line.  Positive is
    interchange-stable in VMEC's sign convention.

    Right panel: a *frozen-equilibrium* pressure scan.  For 41 trial volume
    averaged betas from 0 to ``beta_max``, the explicit ``p'`` terms are
    re-evaluated at fixed geometry. The equilibrium is never re-solved, so
    this is a margin trend, not a family of equilibria.  Four curves against
    trial ``<beta>`` in percent: the ideal margin ``min_s DMerc``, the
    resistive margin ``min_s(-D_R)``, and each of those at the surface
    nearest ``s = 0.5``; a vertical line marks the WOUT's own beta when it is
    inside the scanned range.  The ordinate is a stability margin, favourable
    above zero.  When the scan cannot be built (no valid ``D_R``, or no
    usable pressure normalization) the panel carries the reason as text
    instead.

    Parameters
    ----------
    wout:
        Path to a ``wout_*.nc`` or a :class:`~vmex.core.wout.WoutData`.
    out_path:
        Destination image file.
    beta_max:
        Upper end of the scanned volume-averaged beta, as a fraction (``0.05``
        is 5 %).  Default ``max(0.05, 1.5 * wout.betatotal)``, so the
        equilibrium's own beta always lies inside the scan.  Must be finite
        and positive.
    s_plot_ignore:
        Fraction of the radial grid to drop near the axis, where the Mercier
        terms diverge.  Both panels use rows
        ``max(2, round(s_plot_ignore * ns))`` up to ``ns - 1`` (the edge row
        is always dropped).

    Returns
    -------
    The written ``out_path`` as a :class:`~pathlib.Path`, saved at 200 dpi on
    the Agg backend and closed.
    """
    plt = _import_matplotlib()
    wout, _ = _as_wout(wout)
    ns = int(wout.ns)
    s = normalized_flux_nodes(wout.phi, wout.phipf)[0]
    lo = max(2, int(round(s_plot_ignore * ns)))
    sl = slice(lo, ns - 1)
    if beta_max is None:
        beta_max = max(0.05, 1.5 * float(wout.betatotal))
    if not np.isfinite(beta_max) or beta_max <= 0.0:
        raise ValueError("beta_max must be positive")

    d_r_info = _glasser_d_r_from_wout(wout)
    scan = _frozen_pressure_scan_from_wout(
        wout, d_r_info, np.linspace(0.0, float(beta_max), 41))
    with _rc_context():
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), layout="constrained")
        terms = (
            ("DMerc", r"$D_{Merc}$", "black", "-", 2.0),
            ("DShear", r"$D_{shear}$", _LINE_COLORS[0], "--", 1.4),
            ("DWell", r"$D_{well}$", _LINE_COLORS[1], "-.", 1.4),
            ("DCurr", r"$D_{curr}$", _LINE_COLORS[2], ":", 1.7),
            ("DGeod", r"$D_{geod}$", _LINE_COLORS[3], (0, (5, 2)), 1.4),
        )
        for name, label, color, linestyle, linewidth in terms:
            axes[0].plot(
                s[sl], np.asarray(getattr(wout, name), dtype=float)[sl],
                color=color, linestyle=linestyle, linewidth=linewidth, label=label)
        axes[0].axhline(0.0, color="0.4", linewidth=0.8)
        axes[0].set(xlabel=_S_LABEL, ylabel="Mercier contribution", title="Mercier decomposition")
        axes[0].legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3,
            borderaxespad=0.0, framealpha=1.0, facecolor="white", edgecolor="0.7")

        if scan.get("valid"):
            beta_percent = 100.0 * np.asarray(scan["beta"])
            dmerc = np.asarray(scan["dmerc"]); minus_d_r = -np.asarray(scan["d_r"])
            dmerc_margin = np.nanmin(dmerc[:, sl], axis=1)
            d_r_margin = np.nanmin(minus_d_r[:, sl], axis=1)
            mid = int(np.argmin(np.abs(s - 0.5)))
            axes[1].plot(
                beta_percent, dmerc_margin, color=_LINE_COLORS[0], marker="o",
                markersize=3.0, label=r"ideal: $\min_s D_{Merc}$")
            axes[1].plot(
                beta_percent, d_r_margin, color=_LINE_COLORS[1], linestyle="--",
                marker="s", markersize=3.0, label=r"resistive: $\min_s(-D_R)$")
            axes[1].plot(
                beta_percent, dmerc[:, mid], color=_LINE_COLORS[0], linestyle=":",
                linewidth=1.5, label=rf"$D_{{Merc}}(s={s[mid]:.2f})$")
            axes[1].plot(
                beta_percent, minus_d_r[:, mid], color=_LINE_COLORS[1],
                linestyle="-.", linewidth=1.5, label=rf"$-D_R(s={s[mid]:.2f})$")
            beta_now = 100.0 * float(wout.betatotal)
            if 0.0 < beta_now <= 100.0 * float(beta_max):
                axes[1].axvline(
                    beta_now, color="0.35", linestyle=":", linewidth=1.2,
                    label=rf"WOUT $\beta={beta_now:.2f}\%$")
            axes[1].set_title(f"Frozen-pressure stability margins\n{scan['note']}")
            axes[1].legend(
                loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2,
                borderaxespad=0.0, framealpha=1.0, facecolor="white", edgecolor="0.7")
        else:
            axes[1].text(
                0.5, 0.5, scan.get("note", "pressure scan unavailable"),
                ha="center", va="center", transform=axes[1].transAxes)
            axes[1].set_title("Frozen-equilibrium pressure scan unavailable")
        axes[1].axhline(0.0, color="0.4", linewidth=0.8)
        axes[1].set_xlabel(r"trial $\langle\beta\rangle$ [%]")
        axes[1].set_ylabel("stability margin (>0 favorable)")

        out_path = Path(out_path)
        _save_figure(fig, out_path, dpi=_DPI)
        plt.close(fig)
    return out_path


# ==========================================================================
# Remaining per-figure plotters (wout)
# ==========================================================================

def plot_surfaces(
    wout,
    out_path: str | Path,
    *,
    nzeta: int = 8,
    nradii: int = 8,
    ntheta: int = 160,
) -> Path:
    """Write flux-surface cross-sections at several toroidal angles.

    One subplot per toroidal cut, at ``phi = 2*pi*k/(nfp*nzeta)`` radians for
    ``k = 0 ... nzeta-1``, one field period with the endpoint excluded, since
    that plane repeats the next period's first.  Each subplot draws ``R``
    against ``Z`` in meters on equal axes, with one closed curve per plotted
    surface and a black cross at the magnetic axis.  Subplots are laid out at
    most four to a row.

    Parameters
    ----------
    wout:
        Path to a ``wout_*.nc`` or a :class:`~vmex.core.wout.WoutData`.
    out_path:
        Destination image file.
    nzeta:
        Number of toroidal cuts across the field period.
    nradii:
        Number of flux surfaces per cut.  The full-mesh rows are spread
        evenly over ``0 ... ns - 1`` (axis to LCFS) and de-duplicated, so a
        coarse equilibrium may draw fewer curves than requested.
    ntheta:
        Poloidal samples per curve over ``[0, 2*pi]`` radians, endpoint
        included so each contour closes.

    Returns
    -------
    The written ``out_path`` as a :class:`~pathlib.Path`, saved at 200 dpi on
    the Agg backend and closed.
    """
    plt = _import_matplotlib()
    wout, _ = _as_wout(wout)
    ns, nfp = int(wout.ns), int(wout.nfp)
    theta = np.linspace(0.0, 2.0 * np.pi, ntheta)
    phi = np.linspace(0.0, 2.0 * np.pi / nfp, nzeta, endpoint=False)
    iradii = np.unique(np.round(np.linspace(0, ns - 1, nradii)).astype(int))
    Raxis, Zaxis = axis_rz(wout, phi)

    ncols = min(4, nzeta)
    nrows = int(np.ceil(nzeta / ncols))
    with _rc_context():
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(3.6 * ncols, 3.6 * nrows), squeeze=False,
            layout="constrained",
        )
        flat = axes.ravel()
        for iz in range(nzeta):
            ax = flat[iz]
            for irad in iradii:
                R, Z = surface_rz(wout, s_index=int(irad), theta=theta, phi=phi[iz : iz + 1])
                ax.plot(R[:, 0], Z[:, 0], "-", linewidth=1.0)
            ax.plot(Raxis[iz], Zaxis[iz], "x", color="black", markersize=6)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel(r"$R$ [m]")
            ax.set_ylabel(r"$Z$ [m]")
            ax.set_title(rf"$\phi$ = {phi[iz]:.2f}")
        for iz in range(nzeta, flat.size):
            flat[iz].set_axis_off()
        out_path = Path(out_path)
        _save_figure(fig, out_path, dpi=_DPI)
        plt.close(fig)
    return out_path


def plot_modB(
    wout,
    out_path: str | Path,
    *,
    ntheta: int = 90,
    nphi: int = 180,
) -> Path:
    """Write ``|B|`` contour maps in geometric angles at two radii.

    Two panels of 25 non-filled ``jet`` contours of ``|B|`` in T, each with
    its own colorbar: the toroidal angle ``phi`` in radians on the abscissa
    over one field period ``[0, 2*pi/nfp]``, the poloidal angle ``theta`` in
    radians on the ordinate over ``[0, 2*pi]`` with ticks in multiples of
    ``pi``.  These are the geometric VMEC angles, not Boozer angles, for the
    Boozer picture use :func:`plot_boozmn_modB`.

    The two radii are half-mesh rows ``ns // 2`` and ``ns - 1``, labelled
    "mid radius" and "plasma boundary".  VMEC stores ``|B|`` on the half
    mesh, so the second is the outermost half-mesh surface, half a radial
    cell inside the LCFS.

    Parameters
    ----------
    wout:
        Path to a ``wout_*.nc`` or a :class:`~vmex.core.wout.WoutData`.
    out_path:
        Destination image file.
    ntheta, nphi:
        Poloidal and toroidal samples of the contour grid.

    Returns
    -------
    The written ``out_path`` as a :class:`~pathlib.Path`, saved at 200 dpi on
    the Agg backend and closed.
    """
    plt = _import_matplotlib()
    wout, _ = _as_wout(wout)
    ns = int(wout.ns)
    theta = np.linspace(0.0, 2.0 * np.pi, ntheta)
    phi = np.linspace(0.0, 2.0 * np.pi / int(wout.nfp), nphi)
    phi2d, theta2d = np.meshgrid(phi, theta)

    with _rc_context():
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), layout="constrained")
        for ax, irad, title in (
            (axes[0], ns // 2, "mid radius"),
            (axes[1], ns - 1, "plasma boundary"),
        ):
            B = surface_modB(wout, s_index=int(irad), theta=theta, phi=phi)
            cf = ax.contour(phi2d, theta2d, B, levels=25, cmap=_CMAP_MODB, linewidths=1.0)
            fig.colorbar(cf, ax=ax, label=r"$|B|$ [T]")
            ax.set_title(f"|B| on {title} (one field period)")
            ax.set_xlabel(r"toroidal angle $\phi$")
            ax.set_ylabel(r"poloidal angle $\theta$")
            _pi_ticks(ax, "y")
        out_path = Path(out_path)
        _save_figure(fig, out_path, dpi=_DPI)
        plt.close(fig)
    return out_path


def plot_boundary_3d(
    wout,
    out_path: str | Path,
    *,
    ntheta: int = 180,
    nzeta: int | None = None,
) -> Path:
    """Write the 3-D plasma boundary coloured by ``|B|``.

    The last closed flux surface over the full torus (``phi`` from ``0`` to
    ``2*pi``), rendered as a Cartesian surface with the ``jet`` colormap and a
    horizontal colorbar labelled ``|B|`` in T.  The axes are switched off and
    the box aspect is cubic, so proportions are the machine's own.

    The geometry is the full-mesh LCFS (row ``ns - 1`` of ``rmnc``/``zmns``),
    while the colours come from the outermost *half-mesh* ``|B|`` row, which
    is where VMEC stores field strength, half a radial cell inside.  The
    colour normalization spans that row's own min and max.

    Parameters
    ----------
    wout:
        Path to a ``wout_*.nc`` or a :class:`~vmex.core.wout.WoutData`.
    out_path:
        Destination image file.
    ntheta:
        Poloidal samples of the rendered mesh.
    nzeta:
        Toroidal samples over the full torus.  ``None`` picks
        ``min(720, max(360, 120 * nfp))``, enough that a high-period
        stellarator still reads as smooth.

    Returns
    -------
    The written ``out_path`` as a :class:`~pathlib.Path`, saved at 200 dpi on
    the Agg backend with a tight bounding box, and closed.
    """
    plt = _import_matplotlib()
    wout, _ = _as_wout(wout)
    nfp = int(wout.nfp)
    if nzeta is None:
        nzeta = min(720, max(360, 120 * nfp))

    with _rc_context():
        fig = plt.figure(figsize=(5.6, 4.8), frameon=False)
        ax = fig.add_subplot(111, projection="3d")
        sm = _boundary_3d_panel(ax, wout, ntheta=ntheta, nzeta=int(nzeta))
        cax = fig.add_axes([0.21, 0.86, 0.60, 0.03])
        fig.colorbar(sm, orientation="horizontal", cax=cax).set_label(r"$|B|$ [T]")
        out_path = Path(out_path)
        _save_figure(fig, out_path, dpi=_DPI, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
    return out_path


# ==========================================================================
# plot_wout dispatcher
# ==========================================================================

_WOUT_FIGURES = {
    "summary": ("summary", plot_summary),
    "surfaces": ("surfaces", plot_surfaces),
    "modB": ("modB", plot_modB),
    "stability": ("stability", plot_stability),
    "3d": ("boundary3d", plot_boundary_3d),
}


def plot_wout(
    wout,
    outdir: str | Path,
    which: Sequence[str] = (
        "summary", "surfaces", "modB", "stability", "3d",
    ),
    *,
    name: str | None = None,
    j_pitch: float | None = None,
) -> dict[str, Path]:
    """Write the requested diagnostic figures for a WOUT file.

    Parameters
    ----------
    wout:
        Path to ``wout_*.nc`` or a :class:`~vmex.core.wout.WoutData`.
    outdir:
        Output directory (created if missing).
    which:
        Any subset of ``("summary", "surfaces", "modB", "stability",
        "3d")``.
    name:
        Basename prefix for the figures (default: case name from the path).
    j_pitch:
        Optional physical pitch ``lambda`` for the summary's ``J(alpha, s)``
        panel. This is useful for certifying a maximum-J optimization at the
        same pitch; by default a common trapped pitch is selected automatically.

    Returns a mapping from figure key to the written PNG path.
    """
    data, default_name = _as_wout(wout)
    label = name or default_name
    outdir = _ensure_outdir(outdir)
    unknown = [key for key in which if key not in _WOUT_FIGURES]
    if unknown:
        raise ValueError(f"Unknown figure keys {unknown}; choose from {sorted(_WOUT_FIGURES)}")
    results: dict[str, Path] = {}
    for key in which:
        suffix, fn = _WOUT_FIGURES[key]
        kwargs = {"j_pitch": j_pitch} if key == "summary" else {}
        results[key] = fn(data, outdir / f"{label}_{suffix}.png", **kwargs)
    return results


# ==========================================================================
# Boozer (boozmn) figures
# ==========================================================================

def _load_boozmn(boozmn):
    """Accept a Booz_xform object or a ``boozmn_*.nc`` path."""
    if hasattr(boozmn, "bmnc_b") and hasattr(boozmn, "xm_b"):
        return boozmn
    from booz_xform_jax import Booz_xform

    bx = Booz_xform(verbose=0)
    bx.read_boozmn(str(boozmn))
    return bx


def _boozer_amplitudes(bx):
    bmnc = np.asarray(bx.bmnc_b, dtype=float)
    bmns_raw = getattr(bx, "bmns_b", None)
    bmns = np.zeros_like(bmnc) if bmns_raw is None or np.size(bmns_raw) == 0 else np.asarray(bmns_raw, dtype=float)
    if bmns.shape != bmnc.shape:
        bmns = np.zeros_like(bmnc)
    amp = np.sqrt(bmnc**2 + bmns**2)
    return amp, bmnc, bmns, np.asarray(bx.xm_b, dtype=int), np.asarray(bx.xn_b, dtype=int)


def _boozer_mode_group(m: int, n: int, nfp: int) -> tuple[str, str]:
    if m == 0 and n == 0:
        return "B00", "black"
    if n == 0:
        return "QA (n=0)", "tab:green"
    if m == 0:
        return "Mirror (m=0)", "darkgoldenrod"
    if n == nfp * m:
        return "QH + (n=NFP m)", "tab:purple"
    if n == -nfp * m:
        return "QH - (n=-NFP m)", "tab:cyan"
    return "Other", "tab:red"


def _boozer_modB_grid(bx, *, js: int, ntheta: int = 90, nphi: int = 180):
    _amp, bmnc, bmns, xm, xn = _boozer_amplitudes(bx)
    nfp = int(getattr(bx, "nfp", 1) or 1)
    theta = np.linspace(0.0, 2.0 * np.pi, ntheta)
    phi = np.linspace(0.0, 2.0 * np.pi / nfp, nphi)
    B = _eval_modes(bmnc[:, js], bmns[:, js], xm, xn, theta, phi)
    return theta, phi, B


def boozer_modB_on_surface(boozmn, *, s_index: int = -1, ntheta: int = 90, nphi: int = 180):
    """Boozer ``|B|(theta_B, phi_B)`` on one surface of a Boozer transform.

    Accepts a ``booz_xform_jax.Booz_xform`` object or a ``boozmn_*.nc`` path
    (as produced by :func:`vmex.core.boozer.run_booz_xform`).  ``s_index``
    indexes the computed Boozer surfaces; ``-1`` (the default) selects the
    outermost surface, i.e. ``|B|`` in Boozer coordinates on the LCFS.

    This returns the data rather than a figure. It is the seam for building
    a custom panel where :func:`plot_boozmn_modB` would write a whole file.

    Returns ``(theta_B, phi_B, B)``: the Boozer poloidal angle sampled on
    ``[0, 2*pi]`` in radians, shape ``(ntheta,)``; the Boozer toroidal angle
    sampled on ``[0, 2*pi/nfp]`` in radians (one field period) shape
    ``(nphi,)``; and ``|B|`` in T with shape ``(ntheta, nphi)``, suitable for
    a ``jet`` contour plot.  An ``s_index`` outside the computed range raises
    :exc:`IndexError`.
    """
    bx = _load_boozmn(boozmn)
    ns_b = int(np.asarray(bx.bmnc_b).shape[1])
    if ns_b < 1:
        raise ValueError("Boozer output contains no computed surfaces")
    js = int(s_index) + (ns_b if s_index < 0 else 0)
    if js < 0 or js >= ns_b:
        raise IndexError(f"s_index {s_index} outside Boozer range 0..{ns_b - 1}")
    return _boozer_modB_grid(bx, js=js, ntheta=ntheta, nphi=nphi)


def plot_boozmn_modB(
    boozmn, out_path: str | Path, *, ntheta: int = 90, nphi: int = 180,
    cmap: str = _CMAP_MODB,
) -> Path:
    """Write Boozer-angle ``|B|`` contour maps at mid radius and the edge.

    Two panels of 24 non-filled contours of ``|B|`` in T, each with its own
    colorbar: the Boozer toroidal angle ``phi_B`` in radians on the abscissa
    over one field period ``[0, 2*pi/nfp]``, the Boozer poloidal angle
    ``theta_B`` in radians on the ordinate over ``[0, 2*pi]`` with ticks in
    multiples of ``pi``.  In these angles a quasi-symmetric field shows
    straight, parallel ``|B|`` contours, which is the point of looking at
    them rather than the geometric angles of :func:`plot_modB`.

    The two panels are the computed Boozer surfaces ``ns_b // 2`` and
    ``ns_b - 1``.  Boozer transforms are usually run on a subset of the
    equilibrium's surfaces, so "mid radius" means the middle *computed*
    surface.  When those two indices coincide, a transform with one or two
    computed surfaces, only the outermost panel is drawn.

    Parameters
    ----------
    boozmn:
        A ``booz_xform_jax.Booz_xform`` object or a path to a
        ``boozmn_*.nc``.  Reading a path needs ``booz_xform_jax`` installed.
    out_path:
        Destination image file.
    ntheta, nphi:
        Samples of the contour grid in ``theta_B`` and ``phi_B``.
    cmap:
        Contour colormap, default ``jet`` (the STELLOPT / booz_xform
        convention).  Contours are always non-filled.

    Returns
    -------
    The written ``out_path`` as a :class:`~pathlib.Path`, saved at 200 dpi on
    the Agg backend and closed.
    """
    plt = _import_matplotlib()
    bx = _load_boozmn(boozmn)
    ns_b = int(np.asarray(bx.bmnc_b).shape[1])
    if ns_b < 1:
        raise ValueError("Boozer output contains no computed surfaces")
    selected = [("mid radius", ns_b // 2), ("outermost surface", ns_b - 1)]
    if selected[0][1] == selected[1][1]:
        selected = selected[1:]

    with _rc_context():
        fig, axes = plt.subplots(
            1, len(selected), figsize=(6.6 * len(selected), 4.6), squeeze=False,
            layout="constrained",
        )
        for ax, (title, js) in zip(axes[0], selected):
            theta, phi, B = _boozer_modB_grid(bx, js=js, ntheta=ntheta, nphi=nphi)
            phi2d, theta2d = np.meshgrid(phi, theta)
            cs = ax.contour(phi2d, theta2d, B, levels=24, cmap=cmap, linewidths=1.0)
            fig.colorbar(cs, ax=ax, label=r"$|B|$ [T]")
            ax.set_title(title)
            ax.set_xlabel(r"Boozer toroidal angle $\phi_B$")
            ax.set_ylabel(r"Boozer poloidal angle $\theta_B$")
            _pi_ticks(ax, "y")
            ax.set_ylim(0, 2 * np.pi)
        fig.suptitle("Boozer-coordinate |B| contours")
        out_path = Path(out_path)
        _save_figure(fig, out_path, dpi=_DPI)
        plt.close(fig)
    return out_path


def plot_boozmn_mode_profiles(boozmn, out_path: str | Path, *, max_modes: int = 80) -> Path:
    """Write radial Boozer ``|B|`` mode amplitudes, grouped by symmetry family.

    One log-scaled panel: the mode amplitude
    ``|B_mn| = sqrt(bmnc_b**2 + bmns_b**2)`` in T against the Boozer
    surface label ``s = psi/psi_edge``, one line per mode.  Each line is
    coloured by the symmetry family its ``(m, n)`` belongs to, ``B00``, ``QA
    (n = 0)``, ``Mirror (m = 0)``, ``QH+`` (``n = nfp*m``), ``QH-``
    (``n = -nfp*m``), or ``Other``, with one legend entry per family and the
    ``Other`` family drawn thinner.  A quasi-symmetric design is read off
    this figure as a large gap between its own family and ``Other``.

    Amplitudes are floored at ``1e-16`` T so exact zeros survive the log
    axis, and the radial grid falls back to ``linspace(0, 1, ns_b)`` when the
    file's ``s_b`` does not match the spectrum's surface count.

    Parameters
    ----------
    boozmn:
        A ``booz_xform_jax.Booz_xform`` object or a path to a
        ``boozmn_*.nc``.
    out_path:
        Destination image file.
    max_modes:
        How many modes to draw, taken in descending order of amplitude *on
        the outermost computed surface*, so a mode that matters only in the
        core can be cut.  At least one, capped at the number of modes
        present.

    Returns
    -------
    The written ``out_path`` as a :class:`~pathlib.Path`, saved at 200 dpi on
    the Agg backend and closed.
    """
    plt = _import_matplotlib()
    bx = _load_boozmn(boozmn)
    amp, _bmnc, _bmns, xm, xn = _boozer_amplitudes(bx)
    nfp = int(getattr(bx, "nfp", 1) or 1)
    s_b = np.asarray(getattr(bx, "s_b", ()), dtype=float)
    if s_b.size != amp.shape[1]:
        s_b = np.linspace(0.0, 1.0, amp.shape[1])
    order = np.argsort(-amp[:, -1])[: max(1, min(int(max_modes), amp.shape[0]))]

    with _rc_context():
        fig, ax = plt.subplots(1, 1, figsize=(8.4, 5.2), layout="constrained")
        seen: set[str] = set()
        for idx in order:
            group, color = _boozer_mode_group(int(xm[idx]), int(xn[idx]), nfp)
            label = group if group not in seen else None
            seen.add(group)
            ax.semilogy(
                s_b, np.maximum(amp[idx], 1e-16), color=color,
                alpha=0.9 if label else 0.35, linewidth=1.6 if group != "Other" else 0.9,
                label=label,
            )
        ax.set_xlabel("normalized toroidal flux s")
        ax.set_ylabel(r"$|B_{mn}|$ [T]")
        ax.set_title("Boozer |B| radial spectra by symmetry family")
        if s_b.size > 1 and not np.isclose(s_b.min(), s_b.max()):
            ax.set_xlim(float(s_b.min()), float(s_b.max()))
        ax.legend(loc="best")
        out_path = Path(out_path)
        _save_figure(fig, out_path, dpi=_DPI)
        plt.close(fig)
    return out_path


def plot_boozmn_spectrum(boozmn, out_path: str | Path, *, surface_index: int = -1, nmodes: int = 40) -> Path:
    """Write a log bar chart of the largest Boozer ``|B|`` modes on one surface.

    One bar per mode, sorted by descending amplitude
    ``|B_mn| = sqrt(bmnc_b**2 + bmns_b**2)`` in T on a log ordinate, tick
    labelled ``(m, n)`` with ``n`` in physical units (already multiplied by
    ``nfp``).  Bars are coloured by the same symmetry families as
    :func:`plot_boozmn_mode_profiles` and the legend names them.  Amplitudes
    are floored at ``1e-16`` T for the log axis, and the figure widens with
    the number of bars.

    Parameters
    ----------
    boozmn:
        A ``booz_xform_jax.Booz_xform`` object or a path to a
        ``boozmn_*.nc``.
    out_path:
        Destination image file.
    surface_index:
        Which computed Boozer surface to show; negative values count from the
        end, and the default ``-1`` is the outermost computed surface.  Out of
        range raises :exc:`IndexError`.  The title reports the resolved
        one-based position.
    nmodes:
        How many bars to draw, at least one and capped at the number of modes
        present.

    Returns
    -------
    The written ``out_path`` as a :class:`~pathlib.Path`, saved at 200 dpi on
    the Agg backend and closed.
    """
    plt = _import_matplotlib()
    bx = _load_boozmn(boozmn)
    amp, _bmnc, _bmns, xm, xn = _boozer_amplitudes(bx)
    nfp = int(getattr(bx, "nfp", 1) or 1)
    ns_b = int(amp.shape[1])
    js = int(surface_index) + (ns_b if surface_index < 0 else 0)
    if js < 0 or js >= ns_b:
        raise IndexError(f"surface_index {surface_index} outside Boozer range 0..{ns_b - 1}")
    order = np.argsort(-amp[:, js])[: max(1, min(int(nmodes), amp.shape[0]))]
    colors = [_boozer_mode_group(int(xm[i]), int(xn[i]), nfp)[1] for i in order]

    with _rc_context():
        fig, ax = plt.subplots(1, 1, figsize=(max(8.2, 0.24 * len(order)), 5.0), layout="constrained")
        x = np.arange(len(order))
        ax.bar(x, np.maximum(amp[order, js], 1e-16), color=colors, width=0.8)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([f"({int(xm[i])},{int(xn[i])})" for i in order], rotation=75, ha="right", fontsize=9)
        ax.set_xlabel("Boozer mode (m, n)")
        ax.set_ylabel(r"$|B_{mn}|$ [T]")
        ax.set_title(f"Boozer |B| spectrum, surface {js + 1}/{ns_b}")
        legend = {}
        for i in order:
            group, color = _boozer_mode_group(int(xm[i]), int(xn[i]), nfp)
            legend[group] = color
        ax.legend(
            handles=[plt.Line2D([0], [0], color=c, lw=4, label=g) for g, c in legend.items()],
            loc="best",
        )
        ax.grid(True, axis="y", alpha=0.25)
        out_path = Path(out_path)
        _save_figure(fig, out_path, dpi=_DPI)
        plt.close(fig)
    return out_path


def plot_boozmn(
    boozmn_path: str | Path,
    outdir: str | Path,
    which: Iterable[str] = ("modB", "mode_profiles", "spectrum"),
    *,
    name: str | None = None,
) -> dict[str, Path]:
    """Write the requested Boozer diagnostic figures for a ``boozmn_*.nc`` file.

    The file is read once and the loaded transform is shared by every
    requested figure, so asking for all three costs one netCDF read.  Each
    figure is a 200 dpi PNG written to ``outdir`` as
    ``<name>_modB.png``, ``<name>_mode_profiles.png``, and
    ``<name>_spectrum.png``.

    Parameters
    ----------
    boozmn_path:
        Path to a ``boozmn_*.nc``, as produced by
        :func:`vmex.core.boozer.run_booz_xform`.  Unlike the individual
        plotters this entry point takes a path only, not a loaded
        ``Booz_xform`` object, since it derives the default figure name from
        the filename.  Reading needs ``booz_xform_jax`` installed.
    outdir:
        Output directory; created if missing.
    which:
        Any subset of ``("modB", "mode_profiles", "spectrum")``, dispatched to
        :func:`plot_boozmn_modB`, :func:`plot_boozmn_mode_profiles`, and
        :func:`plot_boozmn_spectrum` respectively.  An unknown key raises
        :exc:`ValueError`.
    name:
        Basename prefix for the figures; defaults to the stem of
        ``boozmn_path``.

    Returns
    -------
    A mapping from each requested figure key to the written PNG path.
    """
    boozmn_path = Path(boozmn_path)
    label = name or boozmn_path.stem
    outdir = _ensure_outdir(outdir)
    bx = _load_boozmn(boozmn_path)
    plotters = {
        "modB": (plot_boozmn_modB, f"{label}_modB.png"),
        "mode_profiles": (plot_boozmn_mode_profiles, f"{label}_mode_profiles.png"),
        "spectrum": (plot_boozmn_spectrum, f"{label}_spectrum.png"),
    }
    results: dict[str, Path] = {}
    for key in which:
        if key not in plotters:
            raise ValueError(f"Unknown boozmn figure key {key!r}; choose from {sorted(plotters)}")
        fn, filename = plotters[key]
        results[key] = fn(bx, outdir / filename)
    return results


# ==========================================================================
# Alpha-particle tracing figures (vmex --trace; see vmex.core.tracing)
# ==========================================================================

def _boozer_boundary_xyz(boozer: dict, theta, zeta):
    """Cartesian points on the outermost Boozer surface at ``(theta_B, zeta_B)``."""
    m, n = boozer["xm_b"], boozer["xn_b"]
    phase = np.multiply.outer(np.asarray(theta), m) - np.multiply.outer(np.asarray(zeta), n)
    R = np.cos(phase) @ boozer["rmnc_b"]
    Z = np.sin(phase) @ boozer["zmns_b"]
    phi = np.asarray(zeta) - np.sin(phase) @ boozer["numns_b"]  # zeta_B = phi + nu
    if boozer.get("asym", False):
        R += np.sin(phase) @ boozer["rmns_b"]
        Z += np.cos(phase) @ boozer["zmnc_b"]
        phi -= np.cos(phase) @ boozer["numnc_b"]
    return R * np.cos(phi), R * np.sin(phi), Z


def plot_tracing(result, outdir: str | Path, *, name: str = "trace") -> dict[str, Path]:
    """Write the ``--trace`` figure set for an :class:`~vmex.core.tracing.AlphaTracingResult`.

    ``<name>_trace.png`` has six panels: the cumulative loss fraction against
    time with its binomial 1-sigma band; the loss locations on the boundary in
    Boozer ``(zeta_B, theta_B)`` (one field period); the birth pitch
    ``v_par/v`` of lost and confined alphas; loss time against birth pitch;
    the loss fraction against birth ``s`` (volume births) or the loss-time
    histogram (surface births); and ``iota(s)`` with the low-order rationals
    ``iota = n N_fp / m`` (``m <= 6``) near which orbits resonate, and the
    birth range of lost alphas.  ``<name>_trace_3d.png`` shows the loss
    locations on the boundary surface in 3-D.
    """
    plt = _import_matplotlib()
    outdir = _ensure_outdir(outdir)
    meta, bz = result.metadata, result.boozer
    lost = np.asarray(result.lost_times) >= 0
    t_loss = np.asarray(result.lost_times)[lost]
    positive_losses = t_loss.size and np.all(t_loss > 0)
    birth = np.asarray(result.initial_conditions)
    final = np.asarray(result.final_states)
    nfp = int(bz["nfp"])
    scale = meta.get("scale_target")
    title = (f"{name}: N={result.nparticles}, {meta.get('birth', 'surface')} births"
             f"{'' if meta.get('birth') == 'volume' else ' s0=%g' % meta.get('s', 0.25)}, "
             f"{'unscaled' if scale is None else 'ARIES-CS ' + scale}"
             f"{', collisional' if meta.get('collisions') else ''}, "
             f"{result.wall_time_s:.0f} s wall — loss {100 * result.loss_fraction:.2f} "
             f"± {100 * result.loss_fraction_sigma:.2f}%")
    written = {}
    with _rc_context():
        fig, ax = plt.subplots(2, 3, figsize=(15, 8.4), layout="constrained")
        (a_f, a_map, a_p), (a_tp, a_b, a_i) = ax
        t, f = np.asarray(result.times), np.asarray(result.loss_fractions)
        keep = t > 0
        t, f = t[keep], f[keep]
        sig = np.sqrt(f * (1 - f) / max(result.nparticles, 1))
        a_f.fill_between(t, f - sig, f + sig, alpha=0.3, linewidth=0, label="1σ")
        a_f.plot(t, f, "-", label="lost")
        a_f.set(xscale="log", xlabel="time [s]", ylabel="cumulative loss fraction",
                ylim=(0, max(0.01, 1.2 * float(np.max(f + sig, initial=0)))))
        a_f.legend(loc="upper left")
        zeta = np.mod(final[lost, 2], 2 * np.pi / nfp)
        theta = np.mod(final[lost, 1], 2 * np.pi)
        h = a_map.hist2d(zeta, theta, bins=(24, 36), range=[[0, 2 * np.pi / nfp], [0, 2 * np.pi]],
                         cmap="Blues", cmin=1)
        fig.colorbar(h[3], ax=a_map, label="lost particles")
        a_map.set(xlabel=r"$\zeta_B$ (one period)", ylabel=r"$\theta_B$", title="loss locations on s = 1")
        bins = np.linspace(-1, 1, 21)
        for mask, label in ((~lost, "confined"), (lost, "lost")):
            if mask.any():  # an empty group has no density
                a_p.hist(birth[mask, 3], bins=bins, density=True, histtype="step", linewidth=2, label=label)
        a_p.set(xlabel=r"birth pitch $v_\parallel/v$", ylabel="density")
        a_p.legend()
        a_tp.scatter(birth[lost, 3], t_loss, s=10)
        a_tp.set(yscale="log" if positive_losses else "linear", xlim=(-1, 1),
                 xlabel=r"birth pitch $v_\parallel/v$", ylabel="loss time [s]")
        if meta.get("birth") == "volume":
            edges = np.linspace(0, 1, 11)
            idx = np.clip(np.digitize(birth[:, 0], edges) - 1, 0, 9)
            count = np.bincount(idx, minlength=10)
            frac = np.bincount(idx, weights=lost, minlength=10) / np.maximum(count, 1)
            err = np.sqrt(frac * (1 - frac) / np.maximum(count, 1))
            mid = 0.5 * (edges[1:] + edges[:-1])
            a_b.errorbar(mid, frac, yerr=err, fmt="o-")
            a_b.set(xlabel="birth s", ylabel="loss fraction", title="loss vs birth radius")
        else:
            tb = (np.geomspace(min(t[0], t_loss.min()) / 2, t[-1], 30)
                  if positive_losses else np.linspace(0, t[-1], 30))
            a_b.hist(t_loss, bins=tb)
            a_b.set(xscale="log" if positive_losses else "linear", xlabel="loss time [s]",
                    ylabel="lost particles", title="loss-time histogram")
        s_b, iota = np.asarray(bz["s"]), np.asarray(bz["iota"])
        a_i.plot(s_b, iota, "-", color="0.2")
        lo, hi = float(np.min(iota)), float(np.max(iota))
        for m in range(1, 7):
            for k in range(-12, 13):
                r = k * nfp / m if k else None
                if r is not None and lo <= r <= hi and np.gcd(abs(k * nfp), m) == 1:
                    a_i.axhline(r, color="0.7", linewidth=0.8)
                    a_i.annotate(f"{k * nfp}/{m}", (1.0, r), fontsize=8, ha="right", va="bottom")
        if lost.any() and meta.get("birth") == "volume":
            a_i.axvspan(float(birth[lost, 0].min()), float(birth[lost, 0].max()), alpha=0.15,
                        label="births of lost particles")
            a_i.legend(loc="best")
        a_i.set(xlabel="s", ylabel=r"$\iota$", title=r"$\iota(s)$ and rationals $nN_{fp}/m$")
        fig.suptitle(title, fontsize=11)
        path = outdir / f"{name}_trace.png"
        _save_figure(fig, path, dpi=_DPI)
        plt.close(fig)
        written["summary"] = path

        fig = plt.figure(figsize=(7, 6), layout="constrained")
        ax3 = fig.add_subplot(projection="3d")
        th, ze = np.meshgrid(np.linspace(0, 2 * np.pi, 48), np.linspace(0, 2 * np.pi, 120))
        X, Y, Z = _boozer_boundary_xyz(bz, th.ravel(), ze.ravel())
        ax3.plot_surface(X.reshape(th.shape), Y.reshape(th.shape), Z.reshape(th.shape),
                         color="0.8", alpha=0.25, linewidth=0)
        if lost.any():
            x, y, z = _boozer_boundary_xyz(bz, final[lost, 1], final[lost, 2])
            sc = ax3.scatter(x, y, z, s=6, c=np.log10(t_loss) if positive_losses else t_loss,
                             cmap="viridis", depthshade=False)
            fig.colorbar(sc, ax=ax3, shrink=0.5,
                         label="log10 loss time [s]" if positive_losses else "loss time [s]")
        ax3.set_axis_off()
        ax3.set_box_aspect((1, 1, 0.35))
        ax3.set_title(f"{name}: {int(lost.sum())} particle loss locations")
        path = outdir / f"{name}_trace_3d.png"
        _save_figure(fig, path, dpi=_DPI)
        plt.close(fig)
        written["3d"] = path
    return written


def _coil_view(ax, surface, coils, colors, elevation):
    """Orthographic view with plasma and filament faces sorted together, far to near."""
    from matplotlib.collections import PolyCollection

    # A single depth order avoids drawing rear coil segments through the plasma.
    def quads(grid):
        across = np.roll(grid, -1, axis=-2)
        return np.stack((grid, across, np.roll(across, -1, axis=-3), np.roll(grid, -1, axis=-3)),
                        axis=-2).reshape(-1, 4, 3)

    faces = quads(surface)
    rgb = colors[..., :3].reshape(-1, 3)
    if coils is not None:
        # A narrow tube is a drawing aid only. Use the local tangent and the coil's mean plane.
        def unit(v):
            return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)

        tangent = unit(np.roll(coils, -1, axis=1) - np.roll(coils, 1, axis=1))
        normal = np.cross(coils, np.roll(coils, -1, axis=1)).sum(axis=1, keepdims=True)
        side = unit(np.cross(tangent, normal))
        angle = np.arange(10)[:, None] * (2 * np.pi / 10)
        offsets = (side[:, :, None] * np.cos(angle) + np.cross(side, tangent)[:, :, None] * np.sin(angle))
        tubes = coils[:, :, None] + 0.004 * np.ptp(surface[..., 0]) * offsets
        light = np.clip(offsets.reshape(-1, 3) @ [0.25, -0.5, 0.83], 0, 1)
        copper = (0.5 + 0.5 * light[:, None]) * [1, 0.59, 0.23]
        faces = np.concatenate((faces, quads(tubes)))
        rgb = np.concatenate((rgb, copper))
    a = np.deg2rad(elevation)
    projected = faces @ np.array([[1, 0, 0], [0, np.sin(a), -np.cos(a)], [0, np.cos(a), np.sin(a)]])
    order = np.argsort(projected[..., 2].mean(axis=1))
    ax.add_collection(PolyCollection(projected[order, :, :2], facecolors=rgb[order], edgecolors="face",
                                     linewidths=0.25))
    ax.autoscale_view()
    ax.margins(0.025)
    ax.set_aspect("equal")
    ax.set_axis_off()


def plot_coils(result, outdir: str | Path, *, name: str = "coils") -> dict[str, Path]:
    """Write the ``--coils`` figure set for a :class:`~vmex.core.coils.CoilResult`.

    ``<name>_coils.png`` has four panels: ``B.n/|B|`` on the boundary over one
    field period; the terms of the objective against the L-BFGS-B iteration; the
    length and largest curvature of each base coil against their limits; and a
    top view of the boundary and the coils.  ``<name>_coils_3d.png`` shows the
    coil assembly and the unobstructed boundary coloured by ``|B.n|/|B|``.
    """
    plt = _import_matplotlib()
    outdir = _ensure_outdir(outdir)
    s, bn, history = result.summary, np.asarray(result.bn), np.asarray(result.history)
    nfp, st = s["nfp"], s["settings"]
    gamma = np.asarray(result.coils.gamma)
    surf = np.asarray(result.surface.gamma)  # (nphi, ntheta, 3), one full torus
    nphi = bn.shape[0] // nfp
    limit = max(float(np.max(np.abs(bn))), 1e-12)
    written = {}
    with _rc_context():
        fig, ((a_bn, a_h), (a_c, a_top)) = plt.subplots(2, 2, figsize=(11, 8.4), layout="constrained")
        h = a_bn.imshow(bn[:nphi].T, origin="lower", aspect="auto", cmap="viridis", vmin=-limit, vmax=limit,
                        extent=(0, 360 / nfp, 0, 360))
        a_bn.grid(False)
        fig.colorbar(h, ax=a_bn, label=r"$B\cdot n/|B|$")
        a_bn.set(xlabel=r"$\phi$ [deg] (one period)", ylabel=r"$\theta$ [deg]", title="normal field on the boundary")
        a_h.semilogy(history.sum(axis=1), color="0.4", lw=3, alpha=0.5, label="total")
        for k, term in enumerate(("normal field", "length", "curvature", "coil-coil distance", "coil-boundary distance")):
            if history[:, k].max() > 0:
                a_h.semilogy(np.where(history[:, k] > 0, history[:, k], np.nan), label=term)
        a_h.set(xlabel="L-BFGS-B iteration", ylabel="objective term", title="optimization",
                ylim=(max(history.sum(axis=1).min() * 1e-4, 1e-300), None))
        a_h.legend(fontsize=9)
        index = np.arange(len(s["lengths_m"]))
        a_c.bar(index - 0.2, np.asarray(s["lengths_m"]) / st["max_length_m"], 0.4, label="length / limit")
        a_c.bar(index + 0.2, np.asarray(s["max_curvatures_per_m"]) / st["max_curvature_per_m"], 0.4,
                label="max curvature / limit")
        a_c.axhline(1.0, color="k", lw=1, ls="--")
        a_c.set(xlabel="coil", xticks=index, ylabel="ratio to the limit", ylim=(0, max(1.35, 1.3 * max(bar.get_height() for bar in a_c.patches))),
                title=(f"min distance: coil-coil {s['min_coil_coil_distance_m']:.3g} m (limit {st['min_coil_distance_m']:.3g})\n"
                       f"coil-boundary {s['min_coil_boundary_distance_m']:.3g} m (limit {st['min_surface_distance_m']:.3g})"))
        a_c.legend(fontsize=9, ncol=2, loc="upper center")
        _coil_view(a_top, surf, gamma, np.broadcast_to([0.65, 0.78, 0.84], surf.shape), 90)
        a_top.set_title("Top view · plasma and coil centerlines")
        fig.suptitle(f"{name}: {s['coils']} coils, mean |B.n|/|B| {s['mean_abs_B_dot_n_over_B']:.2g}, "
                     f"max {s['max_abs_B_dot_n_over_B']:.2g}, {s['optimize_time_s']:.0f} s on {s['platform']}", fontsize=11)
        path = outdir / f"{name}_coils.png"
        _save_figure(fig, path, dpi=_DPI)
        plt.close(fig)
        written["figure"] = path

        fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
        from matplotlib.colors import PowerNorm

        norm, cmap = PowerNorm(0.5, vmin=0, vmax=limit), plt.get_cmap("viridis")
        colors = cmap(norm(np.abs(bn)))
        for ax, curves, title in zip(axes, (gamma, None), ("Coil assembly", "Plasma boundary")):
            _coil_view(ax, surf, curves, colors, 38)
            ax.set_title(title)
        fig.suptitle(f"{name} · {s['coils']} coils · {nfp} field periods")
        fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=axes, location="bottom", shrink=0.65, aspect=40,
                     label=r"Absolute normal field error (square-root scale)  $|B\cdot n|/|B|$")
        path = outdir / f"{name}_coils_3d.png"
        _save_figure(fig, path, dpi=_DPI)
        plt.close(fig)
        written["3d"] = path
    return written
