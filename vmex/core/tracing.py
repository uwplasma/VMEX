"""The vmex-to-ESSOS field handoff, and alpha tracing on top of it.

- :func:`essos_vmec_field` — hand a solved equilibrium (or a wout file) to
  ESSOS as an ``essos.fields.Vmec``, ready for ESSOS tracing, surfaces and
  field queries.  An ESSOS coil field entering a vmex free-boundary solve goes
  the other way through :meth:`~vmex.core.mgrid.MgridField.from_coils`.
- :func:`trace_alphas` — trace fusion-born alpha particles and return the
  loss diagnostics as an :class:`AlphaTracingResult` (``vmex --trace``).

Tracing runs in Boozer coordinates: ``booz_xform_jax`` transforms the
equilibrium, and ``essos.boozer`` integrates the guiding-centre equations
(White; the ``K = 0`` form of SIMSOPT ``GuidingCenterNoKBoozerRHS``) with
fixed-step RK4 over a spline of the ``|B|`` spectrum, in a chart that is
regular on the magnetic axis.  One right-hand side costs about 1 µs per
particle, against 8-10 µs for the VMEC-coordinate field.
A particle is lost when it reaches ``s = 1``.

Births: on one surface ``s`` (default) or through the volume in proportion
to the D-T fusion rate (``birth="volume"``), uniform in pitch ``v_par/v`` over
``[-1, 1)`` and distributed over the angles with the Boozer Jacobian
``abs(G + iota I) / B^2``.  The plasma profiles, for volume births and for
``collisions=True``, are those of Landreman, Buller & Drevlak, PoP 29, 082501
(2022): ``n_D = n_T = n_e / 2 = (n_e0 / 2)(1 - s^5)`` and
``T = T_0 (1 - s)`` with ``n_e0 = 4e20 m^-3`` and ``T_0 = 12 keV``, and the
Bosch-Hale D-T reactivity.  With collisions the Monte Carlo operator of
``essos.boozer`` (pitch-angle scattering, slowing down and energy diffusion
on electrons, D and T) acts after every step, and an alpha whose energy falls
below 1.5 times the local temperature is thermalised (confined).

By default the equilibrium is first scaled in memory to ARIES-CS size
(:func:`~vmex.core.scaling.aries_cs_scales`, ``scale="volavgB"``), because
alpha orbit widths, and hence losses, depend on the absolute field and size.
"""

from __future__ import annotations

import dataclasses
import json
import time
import warnings
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from .._compat import require_optional

# Reference orbit step [s] at Aminor_p = 1.7044 m, scaled with Aminor_p, and
# the relative amplitude below which Boozer |B| modes are dropped
# (docs/howto/trace-alpha-particles.md, convergence table).
TIMESTEP = 1.25e-7
MODE_TOLERANCE = 2e-4
# largest relative energy error of converged collisionless orbits
ENERGY_TOLERANCE = 1e-3
# largest LCFS Fourier amplitude on the truncation edge (m = mpol - 1 or
# |n| = ntor), relative to the m = 1, n = 0 amplitude, of an equilibrium whose
# alpha losses are resolved (docs/howto/trace-alpha-particles.md, "Equilibrium
# resolution"): a coil-driven Landreman-Paul QA at mpol = ntor = 5 sits at 1e-2
# and loses 6-8 % of its alphas; at mpol = ntor = 6 it sits at 1.4e-3 and
# loses 0.9-1.1 %, against 0.7-0.8 % in the coil field itself.
RESOLUTION_TOLERANCE = 3e-3
# default integrator: per-particle error-controlled Dopri8(7) at this tolerance
# (21 equilibria: worst energy error 1.7e-4, six times below ENERGY_TOLERANCE)
METHOD = "adaptive8"
TOLERANCE = 3e-7
METHODS = ("adaptive8", "adaptive", "rk4", "dopri5", "dopri8")
# Landreman, Buller & Drevlak (2022) profiles: n_e0 [m^-3], T_0 [keV].
NE0, T0_KEV = 4e20, 12.0
_DT_COEFFICIENTS = (1.17302e-9, 1.51361e-2, 7.51886e-2, 4.60643e-3, 1.35e-2, -1.0675e-4, 1.366e-5)
_BIRTH_MAX_BATCHES = 1000
_COMPILE_S = [0.0, 0.0]  # compile seconds, listener registered


def _compile_listener(event: str, duration: float, **_: Any) -> None:
    if event.startswith("/jax/core/compile/"):
        _COMPILE_S[0] += float(duration)


def _essos_imports():
    require_optional("essos", "alpha-particle tracing")
    try:
        from essos import constants, dynamics, fields
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "alpha-particle tracing requires ESSOS (`pip install essos`)"
        ) from exc
    return constants, dynamics, fields


def dt_reactivity(T_keV):
    """Bosch & Hale (NF 32, 611, 1992) D-T ``<sigma v>`` [m^3/s] at ``T`` [keV]."""
    T = np.maximum(np.asarray(T_keV, float), 1e-3)
    c = _DT_COEFFICIENTS
    theta = T / (1 - T * (c[1] + T * (c[3] + T * c[5])) / (1 + T * (c[2] + T * (c[4] + T * c[6]))))
    xi = (34.3827**2 / (4 * theta)) ** (1 / 3)
    return 1e-6 * c[0] * theta * np.sqrt(xi / (1124656.0 * T**3)) * np.exp(-3 * xi)


def background_species(ne0: float = NE0, T0_keV: float = T0_KEV):
    """Electrons, D and T on the default profiles, as an ESSOS ``BackgroundSpecies``."""
    import jax.numpy as jnp
    from essos.background_species import BackgroundSpecies
    from essos.constants import ELECTRON_MASS, PROTON_MASS

    s = np.linspace(0.0, 1.0, 101)
    n = ne0 * (1 - s**5)
    T = np.maximum(T0_keV * 1e3 * (1 - s), 10.0)  # eV, floored at the edge
    return BackgroundSpecies(
        3, jnp.array([ELECTRON_MASS / PROTON_MASS, 2.014, 3.016]), jnp.array([-1.0, 1.0, 1.0]),
        jnp.array([n, n / 2, n / 2]), jnp.array([T, T, T]), radial_grid=s)


@dataclasses.dataclass(frozen=True)
class AlphaTracingResult:
    """Alpha-loss diagnostics from one :func:`trace_alphas` call.

    ``initial_conditions`` holds the births ``(s, theta_B, zeta_B, v_par/v)``;
    ``final_states`` holds ``(s, theta_B, zeta_B, v_par, v)`` at the last interior state before
    a loss, thermalisation or final time; ``lost_times`` and
    ``thermalized_times`` are ``-1`` for particles without that outcome. Collisionless ``energy_error``
    is the maximum ``|E/E_initial - 1|`` over accepted steps, per particle.
    With collisions, the reference resets after each collision kick, so the
    metric measures orbital step error separately from collisional changes.
    """

    nparticles: int
    loss_fraction: float
    particles_lost: int
    particles_thermalized: int
    particles_failed: int
    wall_time_s: float
    particle_energy: float
    times: np.ndarray = dataclasses.field(repr=False)
    loss_fractions: np.ndarray = dataclasses.field(repr=False)
    lost_times: np.ndarray = dataclasses.field(repr=False)
    thermalized_times: np.ndarray = dataclasses.field(repr=False)
    initial_conditions: np.ndarray = dataclasses.field(repr=False)
    final_states: np.ndarray = dataclasses.field(repr=False)
    energy_error: np.ndarray = dataclasses.field(repr=False)
    trajectories: np.ndarray = dataclasses.field(repr=False)
    boozer: dict = dataclasses.field(repr=False, default_factory=dict)
    metadata: dict = dataclasses.field(repr=False, default_factory=dict)

    @property
    def loss_fraction_sigma(self) -> float:
        """Binomial standard error of :attr:`loss_fraction`."""
        f = self.loss_fraction
        return float(np.sqrt(f * (1.0 - f) / max(self.nparticles, 1)))

    def save(self, stem: str | Path) -> tuple[Path, Path]:
        """Write ``<stem>_trace.json`` (counts, factors, versions, timing) and
        ``<stem>_trace.npz`` (times, loss fractions, loss times, births and
        final states), so a run can be replotted and compared."""
        stem = Path(stem)
        summary = {
            "nparticles": self.nparticles, "loss_fraction": self.loss_fraction,
            "loss_fraction_sigma": self.loss_fraction_sigma,
            "particles_lost": self.particles_lost,
            "particles_thermalized": self.particles_thermalized,
            "particles_failed": self.particles_failed,
            "wall_time_s": self.wall_time_s,
            "max_energy_error": float(np.max(self.energy_error, initial=0.0)),
            "particle_energy_J": self.particle_energy, **self.metadata,
        }
        json_path = stem.with_name(stem.name + "_trace.json")
        json_path.write_text(json.dumps(summary, indent=2) + "\n")
        npz_path = stem.with_name(stem.name + "_trace.npz")
        np.savez_compressed(
            npz_path, times=self.times, loss_fractions=self.loss_fractions,
            lost_times=self.lost_times, thermalized_times=self.thermalized_times,
            initial_conditions=self.initial_conditions, final_states=self.final_states)
        return json_path, npz_path


def essos_vmec_field(source: Any, **kwargs: Any) -> Any:
    """Build an ESSOS VMEC field from a wout path or :class:`WoutData`.

    In-memory data go straight to ``essos.fields.Vmec.from_arrays``: no file
    is written and gradients flow. Constructor ``kwargs`` pass through.
    """
    _, _, fields = _essos_imports()
    if not hasattr(source, "rmnc"):
        return fields.Vmec(str(Path(source)), **kwargs)
    partners = {}
    if bool(source.lasym):
        partners = {name: getattr(source, name) for name in fields.VMEC_WOUT_PARTNERS.values()
                    if getattr(source, name, None) is not None}
    import jax.numpy as jnp

    # ESSOS keeps non-JAX attributes as static pytree metadata, where NumPy arrays cannot be compared.
    tables = (getattr(source, name) for name in fields.VMEC_WOUT_ARRAYS)
    tables = (jnp.asarray(t) if isinstance(t, np.ndarray) else t for t in tables)
    return fields.Vmec.from_arrays(source.nfp, source.ns, *tables, **kwargs, **partners)


def essos_tracing_fields(wout: Any, coils: Any = None, *, wall: float | None = 0.03, n: int | None = 48,
                         plasma: str = "auto", ntheta: int = 64, nphi: int = 128) -> dict[str, Any]:
    """Keyword arguments for ``essos.dynamics.Tracing`` from axis to wall.

    ``field`` is the ESSOS VMEC field of ``wout`` (path or :class:`WoutData`).
    Outside the LCFS, :class:`~vmex.core.extender.VmecExtender` adds the
    plasma to ``coils`` (ESSOS ``Coils``/field, :class:`MgridField` or an
    ``xyz -> B`` callable; by default the wout's mgrid) and ESSOS
    ``InterpolatedField`` tabulates it on ``n`` x ``n`` x ``2n`` nodes around
    a ``wall`` surface ``wall`` metres outside the LCFS (``n=None`` keeps the
    direct field).  Without an exterior
    field (``wall=None`` or a fixed-boundary wout without coils) orbits stop
    at the LCFS.  Use as ``Tracing(**essos_tracing_fields(wout, coils), ...)``.
    """
    from essos.fields import InterpolatedField
    from essos.surfaces import SurfaceRZFourier

    from .extender import VmecExtender
    from .wout import read_wout

    wout = wout if hasattr(wout, "rmnc") else read_wout(wout)
    field = essos_vmec_field(wout)
    if wall is None or (coils is None and not bool(wout.lfreeb)):
        return {"field": field}
    surface = SurfaceRZFourier.from_vmec(field, ntheta=ntheta, nphi=nphi, offset=wall)
    exterior = VmecExtender.from_wout(wout, external_field=coils, plasma=plasma)
    if n:
        exterior = InterpolatedField.around(exterior, surface, n=n, stellsym=not bool(wout.lasym))
    return {"field": field, "wall": surface, "exterior_field": exterior}


def boundary_geometry(wout, *, mboz: int = 32, nboz: int = 32) -> dict:
    """R, Z and nu Boozer spectra (``rmnc_b``, ``zmns_b``, ``numns_b`` and, if asymmetric, their sine
    partners) of the outermost half-mesh surface, from the host transform."""
    from booz_xform_jax import Booz_xform

    bx = Booz_xform(verbose=0, mboz=int(mboz), nboz=int(nboz))
    bx.read_wout_data(wout, flux=False)
    bx.compute_surfs = [int(bx.ns_in) - 1]
    bx.run()
    keys = ("rmnc_b", "zmns_b", "numns_b") + (("rmns_b", "zmnc_b", "numnc_b") if bx.asym else ())
    return {key: np.asarray(getattr(bx, key))[:, -1] for key in keys}


class _BoozerBoundary(Mapping):
    """Boozer metadata whose outermost-surface geometry is computed on first access (trajectory plots)."""

    def __init__(self, base: dict, geometry_keys: tuple, loader):
        self._data, self._keys, self._loader = dict(base), tuple(geometry_keys), loader

    def __getitem__(self, key):
        if key in self._keys and key not in self._data:
            self._data.update(self._loader())
        return self._data[key]

    def __iter__(self):
        return iter((*self._data, *(k for k in self._keys if k not in self._data)))

    def __len__(self):
        return len(self._data) + sum(k not in self._data for k in self._keys)


def boozer_field(wout, *, mboz: int = 32, nboz: int = 32, mode_tolerance: float = MODE_TOLERANCE,
                 angle_grid: int | None = 6):
    """Run ``booz_xform_jax`` on every surface of ``wout`` and return
    ``(essos.boozer.BoozerField, Booz_xform)``; ``bx`` holds the ``|B|`` spectra, G and I, not the R, Z and nu
    spectra (see :func:`boundary_geometry`)."""
    from inspect import signature

    from booz_xform_jax import Booz_xform
    from essos.boozer import BoozerField

    if bool(wout.lasym):
        if "bmns" not in signature(BoozerField.from_booz).parameters:
            raise ImportError("Non-symmetric tracing requires ESSOS sine-spectrum support; upgrade ESSOS")
    bx = Booz_xform(verbose=0, mboz=int(mboz), nboz=int(nboz))
    bx.read_wout_data(wout, flux=False)
    # The orbits need only |B|, G and I on every surface: one jitted magnetic-only batched pass.
    out = bx.run_jax(magnetic_only=True)
    for name in ("bmnc_b", "bmns_b") if bx.asym else ("bmnc_b",):
        setattr(bx, name, np.asarray(out[name]).T)
    bx.Boozer_G, bx.Boozer_I, bx.s_b = np.asarray(out["bvco_b"]), np.asarray(out["buco_b"]), np.asarray(bx.s_in)
    # ESSOS takes the signed flux factor Phi_edge/(2 pi); its psi = -dpsi_ds for left-handed (signgs = -1) files.
    dpsi_ds = float(np.asarray(wout.phi)[-1]) / (2 * np.pi)
    return BoozerField.from_booz_xform(bx, dpsi_ds=dpsi_ds, mode_tolerance=mode_tolerance, angle_grid=angle_grid), bx


def truncation_message(truncation: float, silence: str) -> str:
    """The warning for a spectrum whose :func:`spectral_truncation` is ``truncation``."""
    return (f"Equilibrium spectrum truncated: edge modes (m = mpol - 1 or |n| = ntor) are {truncation:.1e} "
            f"of m = 1 (threshold {RESOLUTION_TOLERANCE:g}); alpha loss fractions can be several times too "
            "high. Re-solve with larger mpol and ntor (try mpol = ntor >= 6) and check that the loss fraction "
            f"changes by less than its Monte Carlo error, or pass {silence} to silence.")


def spectral_truncation(wout) -> float:
    """Largest LCFS ``R, Z`` amplitude on the truncation edge of ``wout``.

    The amplitude of the modes with ``m = mpol - 1`` or ``|n| = ntor``,
    relative to the ``m = 1, n = 0`` amplitude. Alpha losses from a nearly
    quasi-symmetric field are set by ``|B|`` errors of order 1e-3, so a
    spectrum that has not decayed to that level at its edge carries spurious
    symmetry breaking (see :data:`RESOLUTION_TOLERANCE`).
    """
    xm = np.asarray(wout.xm, dtype=int)
    n = np.abs(np.rint(np.asarray(wout.xn, dtype=float) / int(wout.nfp)).astype(int))
    tables = [wout.rmnc, wout.zmns]
    if bool(wout.lasym):
        tables += [getattr(wout, "rmns", None), getattr(wout, "zmnc", None)]
    edge = np.sqrt(sum(np.asarray(t, dtype=float)[-1] ** 2 for t in tables if t is not None))
    reference = edge[(xm == 1) & (n == 0)]
    if not reference.size or reference.max() <= 0:
        return float("nan")
    tail = (xm == xm.max()) | ((n == n.max()) & (n.max() > 0))
    return float(edge[tail].max() / reference.max())


def _interval_product(a, b):
    products = a[..., :, None] * b[..., None, :]
    return np.stack([np.nextafter(products.min(axis=(-2, -1)), -np.inf),
                     np.nextafter(products.max(axis=(-2, -1)), np.inf)], axis=-1)


def _interval_sum(a, b):
    return np.stack([np.nextafter(a[..., 0] + b[..., 0], -np.inf),
                     np.nextafter(a[..., 1] + b[..., 1], np.inf)], axis=-1)


def _spline_range(knots, coefficients, lo, hi, *, derivative=False):
    """Outward-rounded Bernstein enclosure, including extrapolated end pieces."""
    from math import comb

    knots, coefficients = np.asarray(knots, float), np.asarray(coefficients, float)
    coefficients = np.moveaxis(coefficients, 0, -1) if coefficients.ndim == 3 else coefficients  # ESSOS: (4, intervals, ...)
    if (knots.ndim != 1 or len(knots) < 2 or np.any(np.diff(knots) <= 0)
            or coefficients.ndim != 3 or coefficients.shape[0] != len(knots) - 1
            or coefficients.shape[-1] != 4 or not np.isfinite(knots).all()
            or not np.isfinite(coefficients).all()):
        raise ValueError("Birth sampling requires finite cubic Boozer splines")
    index = np.clip(np.searchsorted(knots, lo, side="right") - 1, 0, len(knots) - 2)
    c = np.stack([coefficients[index, :, ::-1]] * 2, axis=-1)
    if derivative:
        c = _interval_product(c[..., 1:, :], np.stack([np.arange(1, 4)] * 2, axis=-1))
    degree = c.shape[-2] - 1
    left = np.stack([np.nextafter(lo - knots[index], -np.inf),
                     np.nextafter(lo - knots[index], np.inf)], axis=-1)[:, None, :]
    width = np.stack([np.nextafter(hi - lo, -np.inf),
                      np.nextafter(hi - lo, np.inf)], axis=-1)[:, None, :]
    powers_l, powers_w = [np.ones_like(left)], [np.ones_like(width)]
    for _ in range(degree):
        powers_l.append(_interval_product(powers_l[-1], left))
        powers_w.append(_interval_product(powers_w[-1], width))
    power = []
    for k in range(degree + 1):
        value = np.zeros_like(c[..., 0, :])
        for j in range(k, degree + 1):
            term = _interval_product(c[..., j, :], powers_l[j - k])
            value = _interval_sum(value, _interval_product(term, np.array([comb(j, k)] * 2)))
        power.append(_interval_product(value, powers_w[k]))
    bernstein = []
    for j in range(degree + 1):
        value = np.zeros_like(power[0])
        for k in range(j + 1):
            ratio = comb(j, k) / comb(degree, k)
            factor = np.array([np.nextafter(ratio, -np.inf), np.nextafter(ratio, np.inf)])
            value = _interval_sum(value, _interval_product(power[k], factor))
        bernstein.append(value)
    values = np.stack(bernstein)
    if not np.isfinite(values).all():
        raise ValueError("Birth spline bounds must be finite")
    return np.stack([values[..., 0].min(axis=0), values[..., 1].max(axis=0)], axis=-1)


def _birth_bounds(field, s, volume):
    """Conservative |B| lower and |G+iota I| upper bounds for the stored splines."""
    from essos.boozer import BoozerField

    if not isinstance(field, BoozerField):
        raise TypeError("Birth sampling requires an ESSOS BoozerField")
    xm, xn = np.asarray(field.xm), np.asarray(field.xn)
    zero = (xm == 0) & (xn == 0)
    if (xm.ndim != 1 or xm.shape != xn.shape or not zero.any()
            or not np.isfinite(xm).all() or not np.isfinite(xn).all()):
        raise ValueError("Birth sampling requires finite Boozer modes and a constant mode")
    if not np.isfinite(field.b_coef).all() or (field.sine_coef is not None and not np.isfinite(field.sine_coef).all()):
        raise ValueError("Birth sampling requires finite positive |B| splines")
    edges = np.r_[0.0, np.asarray(field.r_knots)[1:-1], 1.0] if volume else np.array([np.sqrt(s)] * 2)
    if volume and (np.any(np.diff(edges) <= 0) or edges[0] != 0 or edges[-1] != 1):
        raise ValueError("Boozer radial knots must lie within the plasma")
    eps = np.finfo(np.asarray(field.b_coef).dtype).eps
    if field.sine_coef is not None:
        eps = max(eps, np.finfo(np.asarray(field.sine_coef).dtype).eps)
    for refinement in range(6):
        lo, hi = edges[:-1], edges[1:]
        if len(lo) * len(xm) > 1_000_000:
            raise ValueError("Cannot bound a finite positive Boozer |B| within the birth-bound work limit")
        cosine = _spline_range(field.r_knots, field.b_coef, lo, hi)
        sine = (np.zeros_like(cosine) if field.sine_coef is None
                else _spline_range(field.r_knots, field.sine_coef, lo, hi))
        radial = np.stack([lo, hi], axis=-1)[:, None, :]
        scale = np.where((xm > 0)[None, :, None], radial, 1.0)
        c, t = _interval_product(cosine, scale), _interval_product(sine, scale)
        amplitude = np.hypot(np.abs(c).max(axis=-1), np.abs(t).max(axis=-1))
        rounding = 128 * (len(xm) + 1 + np.abs(xm).max() + np.abs(xn).max() / field.nfp) * eps * amplitude.sum(axis=1)
        lower = c[:, zero, 0].sum(axis=1) - amplitude[:, ~zero].sum(axis=1) - rounding
        if np.all(lower > 0):
            break
        # Derivative bounds cover the radial and angular gaps between grid points.
        dc = _spline_range(field.r_knots, field.b_coef, lo, hi, derivative=True)
        ds = (np.zeros_like(dc) if field.sine_coef is None
              else _spline_range(field.r_knots, field.sine_coef, lo, hi, derivative=True))
        dc = np.where((xm > 0)[None, :, None], _interval_sum(cosine, _interval_product(radial, dc)), dc)
        ds = np.where((xm > 0)[None, :, None], _interval_sum(sine, _interval_product(radial, ds)), ds)
        dr = np.hypot(np.abs(dc).max(axis=-1), np.abs(ds).max(axis=-1)).sum(axis=1)
        nt = 1 if np.all(xm == 0) else 16 << refinement
        nz = 1 if np.all(xn == 0) else 16 << refinement
        if len(lo) * len(xm) * nt * nz > 100_000_000:
            raise ValueError("Cannot bound a finite positive Boozer |B| within the birth-bound work limit")
        theta, zeta = np.meshgrid((np.arange(nt) + 0.5) * 2 * np.pi / nt,
                                  (np.arange(nz) + 0.5) * 2 * np.pi / (field.nfp * nz))
        mid = (lo + hi) / 2
        # The same polynomial at a point gives a narrow, rounded value enclosure.
        cm = _spline_range(field.r_knots, field.b_coef, mid, mid)
        sm = (np.zeros_like(cm) if field.sine_coef is None
              else _spline_range(field.r_knots, field.sine_coef, mid, mid))
        point_scale = np.stack([np.where(xm > 0, mid[:, None], 1)] * 2, axis=-1)
        cm, sm = _interval_product(cm, point_scale), _interval_product(sm, point_scale)
        point_error = np.diff(cm, axis=-1).sum(axis=(1, 2)) + np.diff(sm, axis=-1).sum(axis=(1, 2))
        grid_min = np.full(len(mid), np.inf)
        chunk = max(1, min(512, 1_000_000 // len(xm)))
        for start in range(0, theta.size, chunk):
            phase = xm[:, None] * theta.ravel()[None, start:start + chunk] - xn[:, None] * zeta.ravel()[None, start:start + chunk]
            grid_min = np.minimum(grid_min, (cm[..., 0] @ np.cos(phase) + sm[..., 0] @ np.sin(phase)).min(axis=1))
        grid_bound = (grid_min - dr * np.maximum(mid - lo, hi - mid) - rounding - point_error
                      - np.pi * (amplitude @ np.abs(xm) / nt + amplitude @ np.abs(xn) / (field.nfp * nz)))
        lower = np.maximum(lower, grid_bound)
        if np.all(lower > 0):
            break
        if volume:
            edges = np.sort(np.r_[edges, mid])
    else:
        raise ValueError("Cannot bound a finite positive Boozer |B|; inspect the field or radial resolution")
    knots, stored = np.asarray(field.s_knots), np.asarray(field.profile_coef)
    coefficients = np.moveaxis(stored, 0, -1)
    if not np.isfinite(coefficients).all():
        raise ValueError("Birth sampling requires finite weights with positive support")
    if volume:
        edges = np.r_[0.0, knots[1:-1], 1.0]
        if np.any(np.diff(edges) <= 0):
            raise ValueError("Boozer profile knots must lie within the plasma")
        lo, hi = edges[:-1], edges[1:]
    else:
        lo = hi = np.array([s])
    profiles = _spline_range(knots, stored, lo, hi)
    jacobian = _interval_sum(profiles[:, 1], _interval_product(profiles[:, 0], profiles[:, 2]))
    numerator = np.abs(jacobian).max()
    magnitude = np.abs(profiles[:, 1]).max() + np.abs(profiles[:, 0]).max() * np.abs(profiles[:, 2]).max()
    numerator += 128 * np.finfo(coefficients.dtype).eps * magnitude
    if volume:
        if not coefficients[:, 1].any() and (not coefficients[:, 0].any() or not coefficients[:, 2].any()):
            numerator = 0.0
    else:
        index = np.clip(np.searchsorted(knots, s, side="right") - 1, 0, len(knots) - 2)
        c, d = coefficients[index], s - knots[index]
        iota, G, current = ((c[:, 0] * d + c[:, 1]) * d + c[:, 2]) * d + c[:, 3]
        if G + iota * current == 0:
            numerator = 0.0
    if not np.isfinite(numerator) or numerator <= 0:
        raise ValueError("Birth sampling requires finite weights with positive support")
    return lower.min(), np.nextafter(numerator, np.inf)


def _fusion_envelope(T0_keV):
    """Bound Bosch–Hale reactivity over the floored radial temperature profile."""
    c = _DT_COEFFICIENTS
    # theta/T is a convex combination of these positive polynomial coefficient ratios.
    ratio = max(1.0, c[2] / (c[2] - c[1]), c[4] / (c[4] - c[3]), c[6] / (c[6] - c[5]))
    temperature = max(T0_keV, 1e-3)
    ratio = min(ratio, 1 + temperature * (c[1] + temperature * c[3]))
    ratio *= 1 + 64 * np.finfo(float).eps
    k = 34.3827**2 / 4
    x = max(2 / 3, np.exp((np.log(k) - np.log(temperature) - np.log(ratio)) / 3)
            * (1 - 64 * np.finfo(float).eps))
    # x^2 exp(-3x) decreases for x >= 2/3; the density factor (1-s^5)^2 <= 1.
    bound = 1e-6 * c[0] * ratio**1.5 * x**2 * np.exp(-3 * x) / np.sqrt(1124656.0 * k)
    return np.nextafter(bound * (1 + 64 * np.finfo(float).eps), np.inf)


def sample_births(field, n: int, *, s: float = 0.25, birth: str = "surface",
                  seed: int = 42, ne0: float = NE0, T0_keV: float = T0_KEV):
    """Sample with a fixed conservative bound and 64-bit birth probabilities.

    The caller's runtime precision is restored; tracing precision is unchanged.
    """
    import jax
    import jax.numpy as jnp
    try:
        from jax import enable_x64
    except ImportError:  # JAX < 0.7
        from jax.experimental import enable_x64  # type: ignore[no-redef]

    with enable_x64(True):
        if (not isinstance(n, (int, np.integer)) or n < 1 or birth not in ("surface", "volume")
                or not np.isfinite(s) or not 0 <= s <= 1 or not isinstance(field.nfp, (int, np.integer))
                or field.nfp < 1):
            raise ValueError("Birth sampling requires positive n/nfp, s in [0,1], and birth='surface' or 'volume'")
        volume = birth == "volume"
        if volume and (not np.isfinite(ne0) or ne0 <= 0 or not np.isfinite(T0_keV) or T0_keV <= 0):
            raise ValueError("Volume births require finite positive density and temperature for positive support")
        B_lower, jacobian_bound = _birth_bounds(field, s, volume)
        source_bound = _fusion_envelope(T0_keV) if volume else 1.0
        if not np.isfinite(source_bound) or source_bound <= 0:
            raise ValueError("Volume births require a finite, positive fusion envelope")
        rng = np.random.default_rng(int(seed))
        modB = jax.jit(jax.vmap(field.modB))
        out: list[np.ndarray] = []
        accepted = 0
        m = min(65_536, max(64, 4 * int(n)), max(1, 1_000_000 // field.xm.size))
        for _ in range(_BIRTH_MAX_BATCHES):
            ss = np.full(m, float(s)) if birth == "surface" else rng.uniform(0.0, 1.0, m)
            th = rng.uniform(0.0, 2 * np.pi, m)
            ze = rng.uniform(0.0, 2 * np.pi / field.nfp, m)
            B = np.asarray(modB(jnp.asarray(ss), jnp.asarray(th), jnp.asarray(ze)))
            if not np.isfinite(B).all() or np.any(B <= 0):
                raise ValueError("Birth sampling requires finite positive |B|")
            iota, G, current = field.profiles(jnp.asarray(ss))[0].T
            # Normalize before squaring: field strength and Jacobian scales cancel.
            weight = np.abs(np.asarray(G + iota * current)) / jacobian_bound * (B_lower / B)**2
            if volume:
                # The constant density scale cancels from the normalized distribution.
                weight *= (1 - ss**5) ** 2 * dt_reactivity(T0_keV * (1 - ss)) / source_bound
            if not np.isfinite(weight).all() or np.any(weight < 0) or np.any(weight > 1):
                raise ValueError("Invalid birth weight or rejection envelope violation")
            keep = rng.uniform(0.0, 1.0, m) < weight
            out.append(np.stack([ss, th, ze, rng.uniform(-1.0, 1.0, m)], axis=1)[keep])
            accepted += int(keep.sum())
            if accepted >= n:
                break
        else:
            raise ValueError("Birth sampling exceeded its proposal limit; inspect the field and acceptance rate")
        return np.concatenate(out)[:n]


def _particle_parameters(energy_eV, mass, charge):
    """Validate optional energy [eV], mass [kg] and signed charge [C]; None keeps the alpha value."""
    out = []
    for name, value in (("energy_eV", energy_eV), ("mass", mass), ("charge", charge)):
        if value is not None:
            try:
                value = float(value) if np.ndim(value) == 0 else np.nan
            except (TypeError, ValueError, OverflowError):
                value = np.nan
            if not np.isfinite(value) or (value == 0 if name == "charge" else value <= 0):
                raise ValueError(f"{name} must be a finite {'nonzero' if name == 'charge' else 'positive'} scalar")
        out.append(value)
    return tuple(out)


def trace_alphas(
    source: Any,
    *,
    tmax: float = 1e-2,
    nparticles: int = 500,
    s: float = 0.25,
    seed: int = 42,
    timestep: float | None = None,
    method: str = METHOD,
    tolerance: float = TOLERANCE,
    compact: bool | None = None,
    times_to_trace: int = 1000,
    scale: str | None = "volavgB",
    birth: str = "surface",
    collisions: bool = False,
    ne0: float = NE0,
    T0_keV: float = T0_KEV,
    mboz: int = 32,
    nboz: int = 32,
    mode_tolerance: float = MODE_TOLERANCE,
    angle_grid: int | None = 6,
    energy_eV: float | None = None,
    mass: float | None = None,
    charge: float | None = None,
    progress: Any = None,
    devices: Any = None,
    check_resolution: bool = True,
) -> AlphaTracingResult:
    """Trace charged guiding centers; defaults remain fusion-born alphas.

    Parameters
    ----------
    source:
        Path to a ``wout_*.nc`` file, or an in-memory
        :class:`~vmex.core.wout.WoutData`.
    tmax, timestep, times_to_trace:
        Horizon [s]; RK4 step [s] (``None``: :data:`TIMESTEP` times
        ``Aminor_p / 1.7044 m``); samples of the loss-fraction curve.
    nparticles, s, seed, birth:
        Ensemble size, launch surface (``birth="surface"``) and seed;
        ``birth="volume"`` samples the D-T birth profile instead.
    scale:
        :data:`~vmex.core.scaling.SCALE_TARGETS` convention to scale the
        equilibrium to ARIES-CS size in memory first, or ``None``.
    collisions, ne0, T0_keV:
        Monte Carlo collisions on the default background, with on-axis
        electron density [m^-3] and temperature [keV] (also the volume
        birth profile).
    mboz, nboz, mode_tolerance:
        Boozer resolution and the relative amplitude of dropped modes.
    angle_grid:
        ESSOS angular table points per shortest wavelength (default 6);
        ``None`` evaluates the retained Fourier spectrum directly.
    method, tolerance:
        ``"adaptive8"`` (default) and ``"adaptive"`` control each particle's
        Dopri8 or Dopri5 step to the embedded-error ``tolerance``, so
        ``timestep`` is only the first trial step; ``"rk4"``, ``"dopri5"`` and
        ``"dopri8"`` take fixed steps of ``timestep``.
    compact:
        Enable survivor compaction when supported; ``False`` disables it.
    energy_eV, mass, charge:
        Optional kinetic energy [eV], mass [kg] and signed charge [C].
        Each omitted value retains its fusion-alpha default. This does not
        change the birth measure or the collisional background; with
        ``collisions=True`` any particle below 1.5 times the local temperature
        is counted as thermalised, so low-energy ions (a few keV against
        ``T0_keV``) thermalise almost at once.
    progress:
        ``None``, or ``progress(done, total)``, called as the horizon advances
        (ESSOS runs it in host-side chunks; the orbits are unchanged).
    devices:
        JAX devices the particles are split over.  ``None`` uses every CPU
        device of this process but only its first GPU: each adaptive step
        ends with a cross-device check, which costs little between CPU cores
        but made two A4000s 3x slower than one.  Pass ``jax.local_devices()``
        to split over every GPU anyway.
    check_resolution:
        Warn when :func:`spectral_truncation` exceeds
        :data:`RESOLUTION_TOLERANCE` (see :func:`truncation_message`).

    ``wall_time_s`` measures orbit integration. Metadata additionally reports
    setup and total API wall times. ``compile_time_s`` includes JAX compilation
    during setup; ``trace_compile_time_s`` covers integration only. Compilation
    telemetry overlaps wall time and must not be added to it.
    """
    total_start = time.perf_counter()
    energy_eV, mass, charge = _particle_parameters(energy_eV, mass, charge)
    import jax

    require_optional("essos", "alpha-particle tracing")
    from essos import constants
    from essos.boozer import trace_boozer

    mass = constants.ALPHA_PARTICLE_MASS if mass is None else mass
    charge = constants.ALPHA_PARTICLE_CHARGE if charge is None else charge
    energy = constants.FUSION_ALPHA_PARTICLE_ENERGY if energy_eV is None else energy_eV * constants.ELEMENTARY_CHARGE
    speed = float(np.sqrt(2 * energy / mass))
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("energy and mass must produce a finite positive speed")

    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    if not (np.isfinite(tolerance) and tolerance > 0):
        raise ValueError("tolerance must be positive and finite")
    if angle_grid is not None and (isinstance(angle_grid, bool) or not isinstance(angle_grid, (int, np.integer))
                                   or angle_grid < 1):
        raise ValueError("angle_grid must be a positive integer or None")
    compact = compact is None or bool(compact)
    if devices is None:
        devices = jax.local_devices()
        if jax.default_backend() != "cpu":
            devices = devices[:1]
    devices = list(devices)
    trace_kwargs = dict(compact=compact, method=method)
    if method.startswith("adaptive"):
        trace_kwargs["tolerance"] = float(tolerance)

    from .scaling import SCALE_TARGETS, aries_cs_scales, scale_wout
    from .wout import read_wout

    wout = source if hasattr(source, "rmnc") else read_wout(source)
    b_scale = r_scale = 1.0
    if scale is not None:
        b_scale, r_scale = aries_cs_scales(wout, scale)
        wout = scale_wout(wout, b_scale=b_scale, r_scale=r_scale)
    truncation = spectral_truncation(wout)
    if check_resolution and truncation > RESOLUTION_TOLERANCE:
        warnings.warn(truncation_message(truncation, "check_resolution=False"), RuntimeWarning, stacklevel=2)
    if timestep is None:
        timestep = TIMESTEP * float(wout.Aminor_p) / SCALE_TARGETS["volavgB"][1]
    if not _COMPILE_S[1]:
        jax.monitoring.register_event_duration_secs_listener(_compile_listener)
        _COMPILE_S[1] = 1.0
    compile_start = _COMPILE_S[0]
    field, bx = boozer_field(wout, mboz=mboz, nboz=nboz, mode_tolerance=mode_tolerance,
                             angle_grid=angle_grid)
    births = sample_births(field, nparticles, s=s, birth=birth, seed=seed, ne0=ne0, T0_keV=T0_keV)
    start = time.perf_counter()
    trace_compile_start = _COMPILE_S[0]
    trace = trace_boozer(
        field, *births.T, speed=speed, mass=mass,
        charge=charge, tmax=float(tmax), timestep=float(timestep),
        n_save=min(int(times_to_trace), 101), seed=int(seed),
        species=background_species(ne0, T0_keV) if collisions else None,
        progress=progress, devices=devices, **trace_kwargs)
    wall = time.perf_counter() - start
    times = np.linspace(0.0, float(tmax), int(times_to_trace))
    lost = trace.loss_times >= 0
    failed = (~np.isfinite(trace.states).all(axis=(1, 2)) |
              ~np.isfinite(trace.energy_error) |
              np.asarray(getattr(trace, "failed", np.zeros(nparticles, dtype=bool))))
    if failed.any():
        raise ValueError(f"{failed.sum()} alpha trajectories failed; loss fraction is undefined. "
                         "Reduce the timestep or inspect the field")
    loss_fractions = np.array([(trace.loss_times[lost] <= t).sum() for t in times]) / nparticles
    keys = ("rmnc_b", "zmns_b", "numns_b") + (("rmns_b", "zmnc_b", "numnc_b") if bx.asym else ())
    boundary = _BoozerBoundary(dict(xm_b=np.asarray(bx.xm_b), xn_b=np.asarray(bx.xn_b), nfp=int(bx.nfp),
                                    asym=bool(bx.asym), s=np.asarray(bx.s_b), iota=np.asarray(bx.iota)),
                               keys, lambda: boundary_geometry(wout, mboz=mboz, nboz=nboz))
    result = AlphaTracingResult(
        nparticles=int(nparticles), loss_fraction=float(lost.mean()),
        particles_lost=int(lost.sum()),
        particles_thermalized=int((trace.thermalized_times >= 0).sum()),
        particles_failed=int(failed.sum()), wall_time_s=float(wall),
        particle_energy=float(energy), times=times, loss_fractions=loss_fractions,
        lost_times=trace.loss_times, thermalized_times=trace.thermalized_times,
        initial_conditions=births, final_states=trace.states[:, -1],
        energy_error=trace.energy_error, trajectories=trace.states,
        boozer=boundary,
    )
    result.metadata.update(
        tmax=float(tmax), timestep=float(timestep), s=float(s), seed=int(seed),
        birth=birth, collisions=bool(collisions), ne0=float(ne0), T0_keV=float(T0_keV),
        method=method, tolerance=float(tolerance) if method.startswith("adaptive") else None,
        integrator=(f"adaptive {'Dopri8' if method == 'adaptive8' else 'Dopri5'}, tolerance {tolerance:g}"
                    if method.startswith("adaptive") else f"{method.upper()}") + " (Boozer guiding centre)",
        compact=bool(compact), boozer_modes=int(field.xm.size), spectral_truncation=truncation,
        mode_tolerance=float(mode_tolerance), mboz=int(mboz), nboz=int(nboz),
        angle_grid=None if angle_grid is None else int(angle_grid),
        angle_table=field.table is not None,
        scale_target=scale, b_scale=b_scale, r_scale=r_scale,
        volavgB=float(wout.volavgB), Aminor_p=float(wout.Aminor_p),
        compile_time_s=_COMPILE_S[0] - compile_start,
        trace_compile_time_s=_COMPILE_S[0] - trace_compile_start,
        setup_time_s=start - total_start,
        devices=len(devices), platform=devices[0].platform,
        versions={name: version(name) for name in ("vmex", "essos", "jax", "booz_xform_jax")},
        particle_mass_kg=float(mass), particle_charge_C=float(charge),
    )
    result.metadata["total_wall_time_s"] = time.perf_counter() - total_start
    return result
