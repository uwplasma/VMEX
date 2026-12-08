"""MAKEGRID mgrid file IO and differentiable field interpolation.

This module is the clean-core home of the VMEC free-boundary external-field
inputs:

- :class:`MgridData`, an immutable snapshot of a VMEC2000/MAKEGRID mgrid
  netCDF file (grid extents, dimensions, per-coil-group cylindrical field
  tables, coil-group labels, raw currents).
- :func:`read_mgrid` / :func:`write_mgrid`, netCDF round-trip in the exact
  MAKEGRID layout consumed by VMEC2000's ``read_mgrid`` (NETCDF3 classic,
  ``br_001``/``bp_001``/``bz_001``… variables on ``(phi, zee, rad)``).
- :class:`MgridField`, a JAX pytree wrapping the field tables plus external
  currents with extcur-scaled trilinear interpolation of
  ``B(r, phi, z)`` that is jit- and grad-compatible.
- :func:`tabulate_cartesian_field`, sample an ESSOS-, SIMSOPT-, or plain
  callable Cartesian Biot--Savart field into the same one-group mgrid
  representation used by the fused free-boundary solver.
- :meth:`MgridField.from_coils`, the ESSOS-to-vmex seam in one call: an
  ``essos.coils.Coils`` set becomes the external field of a free-boundary
  solve, with grid bounds defaulted from the coil bounding box.

VMEC2000 counterpart: ``Sources/NESTOR_vacuum/mgrid_mod.f`` (read_mgrid,
becoil).  The IO layer is ported from the legacy parity-proven
``vmex.solvers.free_boundary.mgrid``; the interpolation kernel from
``vmex.external_fields.mgrid_jax``.

ESSOS feature-branch compatibility
----------------------------------
ESSOS's unmerged ``feature/mgrid-from-coils`` branch uses the same netCDF
layout, dimensions, and ``(phi, zee, rad)`` field ordering. Known convention
divergences:

- **Label padding**: ESSOS centers coil-group names in 30 characters and
  replaces spaces with underscores (SIMSOPT ``to_mgrid`` convention);
  MAKEGRID left-justifies and pads with blanks.  :func:`write_mgrid` follows
  MAKEGRID (blank padding); :func:`read_mgrid` strips trailing whitespace so
  either style reads back cleanly (underscore-padded ESSOS names keep their
  underscores, exactly as ESSOS' own reader returns them).
- **stringsize**: ESSOS always writes ``stringsize = 30``; :func:`write_mgrid`
  preserves the label width of the data being written (min 30) so round-trips
  of MAKEGRID files with longer labels do not truncate.
- **mgrid_mode**: ESSOS' writer hard-codes ``"N"`` and its reader exposes the
  per-group sums ``br``/``bp``/``bz`` and unit ``raw_coil_cur``;
  :class:`MgridData` keeps the mode and raw currents from the file and leaves
  scaling to :class:`MgridField` via ``extcur``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .errors import INPUT_ERROR_FLAG, WERROR_MESSAGES, MgridNotFoundError, VmecInputError
from ._netcdf import assign_array

_FIELD_RE = re.compile(r"^(br|bp|bz)_(\d{3})$")

#: Default coil-group label width used by MAKEGRID (and ESSOS).
_STRINGSIZE = 30

@dataclass(frozen=True)
class MgridData:
    """Contents of a VMEC2000/MAKEGRID mgrid netCDF file.

    Field arrays are stored per coil group with shape ``(nextcur, kp, jz,
    ir)`` — the netCDF per-group ``(phi, zee, rad)`` layout stacked along a
    leading coil-group axis.  Fields are *unscaled* coil-group responses; the
    physical field is ``sum_g extcur[g] * B_g`` in every mode, as in
    VMEC2000.  A mode-``S`` table is per unit current (``EXTCUR`` in A); a
    mode-``R``/``N`` table carries the coil currents ``raw_coil_cur`` (MAKEGRID
    raw mode, ``EXTCUR`` near one).  VMEC2000 never reads ``raw_coil_cur``
    beyond storing it.

    VMEC2000 counterpart: the module variables filled by ``read_mgrid`` in
    ``Sources/NESTOR_vacuum/mgrid_mod.f``.
    """

    #: Grid extents (meters), inclusive at both ends for R and Z.
    rmin: float
    rmax: float
    zmin: float
    zmax: float
    #: Grid dimensions: ir radial, jz vertical, kp toroidal planes per period.
    ir: int
    jz: int
    kp: int
    #: Number of field periods; the phi grid spans [0, 2*pi/nfp), endpoint
    #: excluded (plane kp would repeat plane 0 of the next period).
    nfp: int
    #: Number of external coil groups (independently scalable currents).
    nextcur: int
    #: "S" (scaled, per unit current), "R" (raw currents), or "N" (none/raw).
    mgrid_mode: str
    #: Coil-group labels, trailing whitespace stripped (len == nextcur).
    coil_groups: tuple[str, ...]
    #: Currents the file was computed with (len == nextcur).
    raw_coil_cur: tuple[float, ...]
    #: Cylindrical field tables, shape (nextcur, kp, jz, ir) each.
    br: np.ndarray
    bp: np.ndarray
    bz: np.ndarray

    def __post_init__(self) -> None:
        expected = (int(self.nextcur), int(self.kp), int(self.jz), int(self.ir))
        for name in ("br", "bp", "bz"):
            arr = getattr(self, name)
            if tuple(np.shape(arr)) != expected:
                raise ValueError(f"mgrid {name} shape {np.shape(arr)} != expected {expected}")
        if len(self.coil_groups) != int(self.nextcur):
            raise ValueError(f"coil_groups length {len(self.coil_groups)} != nextcur {self.nextcur}")
        if len(self.raw_coil_cur) != int(self.nextcur):
            raise ValueError(f"raw_coil_cur length {len(self.raw_coil_cur)} != nextcur {self.nextcur}")


def _decode_char_scalar(x: Any) -> str:
    """Decode a netCDF char scalar/1-D char array to a stripped Python str."""

    arr = np.asarray(x)
    if arr.dtype.kind == "S":
        if arr.ndim == 0:
            return arr.tobytes().decode(errors="ignore").rstrip("\x00").strip()
        return b"".join(arr.reshape(-1).tolist()).decode(errors="ignore").rstrip("\x00").strip()
    if arr.dtype.kind == "U":
        if arr.ndim == 0:
            return str(arr.item()).strip()
        return "".join(arr.reshape(-1).tolist()).strip()
    return str(arr).strip()


def _file_currents(mgrid_mode: str, raw_coil_cur: Any) -> np.ndarray:
    """Per-group table multipliers that give the file's own field.

    A per-ampere (mode ``S``) table is multiplied by ``raw_coil_cur``; a mode
    ``R``/``N`` table already carries its currents, so it is multiplied by one.
    """
    raw = np.asarray(raw_coil_cur, dtype=np.float64).reshape(-1)
    if str(mgrid_mode).upper().startswith(("R", "N")):
        return np.where(raw != 0.0, 1.0, 0.0)
    return raw


def deck_extcur(extcur: Any, data: MgridData) -> np.ndarray:
    """A deck's ``EXTCUR`` laid out on the mgrid's ``nextcur`` coil groups.

    Missing trailing entries are zero (groups left off), as in VMEC2000, whose
    ``read_mgrid`` loops over the file's groups and reads ``extcur(ig)`` from a
    300-entry, zero-filled array.  Entries *beyond* ``nextcur`` are the one
    case VMEC2000 drops silently: a nonzero one means the deck was written for
    a different mgrid (VMEC++ rejects any length mismatch), and the run would
    use none of that current.  Trailing zeros are harmless padding and pass.

    Raises
    ------
    VmecInputError
        If a nonzero ``EXTCUR`` entry has no coil group in the mgrid.
    """

    deck = np.atleast_1d(np.asarray([] if extcur is None else extcur, dtype=float)).ravel()
    n = int(data.nextcur)
    dropped = np.flatnonzero(deck[n:] != 0.0) + n
    if dropped.size:
        listed = ", ".join(f"EXTCUR({i + 1}) = {deck[i]:g}" for i in dropped)
        raise VmecInputError(
            WERROR_MESSAGES[INPUT_ERROR_FLAG],
            hint=(f"the mgrid has {n} coil group{'s' if n != 1 else ''} but the deck sets {listed}; "
                  "VMEC2000 would silently ignore these currents and VMEC++ rejects the deck. "
                  "Use the mgrid the deck was written for, or remove the extra EXTCUR entries"),
        )
    out = np.zeros((n,), dtype=float)
    out[:min(deck.size, n)] = deck[:n]
    return out


def read_mgrid(path: str | Path, *, sum_groups: bool = False,
               extcur: Any | None = None) -> MgridData:
    """Read a VMEC2000/MAKEGRID mgrid netCDF file.

    With ``sum_groups``, the coil groups are summed while reading, one group
    at a time, into a single per-ampere group of unit current: the field of
    fixed currents ``extcur`` (default: the file's own, as in
    :meth:`MgridField.from_mgrid_data`) at ``1/nextcur`` of the memory and
    interpolation cost.  Groups whose current is zero are not read.  The
    per-group currents are then no longer separate parameters, so this is for
    tracing and field evaluation, not for a solve that varies ``EXTCUR``.

    Raises
    ------
    MgridNotFoundError
        If the file does not exist or is not a readable netCDF dataset
        (host-side check; nothing here is traced).
    """

    try:
        import netCDF4  # noqa: PLC0415 - optional heavy dependency
    except Exception as exc:  # pragma: no cover - environment-specific
        raise RuntimeError("netCDF4 is required for mgrid loading") from exc

    p = Path(path).expanduser()
    if not p.is_file():
        raise MgridNotFoundError(
            message=f"mgrid file not found: {p}",
            hint="check MGRID_FILE in the input deck (path is resolved relative to cwd)",
            path=str(p),
        )
    try:
        ds = netCDF4.Dataset(str(p))
    except Exception as exc:
        raise MgridNotFoundError(
            message=f"mgrid file could not be opened as netCDF: {p} ({exc})",
            hint="the file exists but is not a valid MAKEGRID netCDF mgrid",
            path=str(p),
        ) from exc

    with ds:

        def _scalar(name: str, cast):
            if name not in ds.variables:
                raise KeyError(f"Missing mgrid variable: {name}")
            return cast(np.asarray(ds.variables[name][()]).item())

        ir = _scalar("ir", int)
        jz = _scalar("jz", int)
        kp = _scalar("kp", int)
        nfp = _scalar("nfp", int)
        nextcur = _scalar("nextcur", int)
        rmin = _scalar("rmin", float)
        rmax = _scalar("rmax", float)
        zmin = _scalar("zmin", float)
        zmax = _scalar("zmax", float)

        mode = "S"
        mode_var = ds.variables.get("mgrid_mode")
        if mode_var is not None:
            mode = _decode_char_scalar(mode_var[:]) or "S"

        coil_groups: tuple[str, ...] = tuple(f"group_{i + 1:03d}" for i in range(nextcur))
        cg_var = ds.variables.get("coil_group")
        if cg_var is not None:
            cg = np.asarray(cg_var[:])
            if cg.ndim == 2:
                coil_groups = tuple(_decode_char_scalar(cg[i, :]) for i in range(cg.shape[0]))
            else:
                coil_groups = (_decode_char_scalar(cg),)
            coil_groups = coil_groups[:nextcur]

        raw_cur: tuple[float, ...] = tuple(1.0 for _ in range(nextcur))
        cur_var = ds.variables.get("raw_coil_cur")
        if cur_var is not None:
            raw_cur = tuple(float(v) for v in np.asarray(cur_var[:]).reshape(-1))[:nextcur]

        if extcur is not None and not sum_groups:
            raise ValueError("extcur applies only with sum_groups=True; "
                             "otherwise pass it to MgridField.from_mgrid_data")
        weights = (_file_currents(mode, raw_cur) if extcur is None
                   else np.asarray(extcur, dtype=np.float64).reshape(-1))
        if weights.size != nextcur:
            raise ValueError(f"extcur length {weights.size} does not match nextcur {nextcur}")
        groups = 1 if sum_groups else nextcur
        br = np.zeros((groups, kp, jz, ir), dtype=np.float64)
        bp = np.zeros((groups, kp, jz, ir), dtype=np.float64)
        bz = np.zeros((groups, kp, jz, ir), dtype=np.float64)
        outs = {"br": br, "bp": bp, "bz": bz}
        for name, var in ds.variables.items():
            m = _FIELD_RE.match(name)
            if not m:
                continue
            idx = int(m.group(2)) - 1
            if not (0 <= idx < nextcur) or (sum_groups and weights[idx] == 0.0):
                continue
            v = np.asarray(var[:], dtype=np.float64)
            if v.shape != (kp, jz, ir):
                raise ValueError(f"{name} shape {v.shape} != expected {(kp, jz, ir)}")
            if sum_groups:
                outs[m.group(1)][0] += weights[idx] * v
            else:
                outs[m.group(1)][idx, :, :, :] = v

    if sum_groups:
        mode, coil_groups, raw_cur = "S", (f"sum of {nextcur} groups",), (1.0,)
        nextcur = 1
    return MgridData(
        rmin=rmin,
        rmax=rmax,
        zmin=zmin,
        zmax=zmax,
        ir=ir,
        jz=jz,
        kp=kp,
        nfp=nfp,
        nextcur=nextcur,
        mgrid_mode=mode,
        coil_groups=coil_groups,
        raw_coil_cur=raw_cur,
        br=br,
        bp=bp,
        bz=bz,
    )


def write_mgrid(path: str | Path, data: MgridData) -> None:
    """Write ``data`` as a MAKEGRID-layout netCDF file (NETCDF3 classic).

    Dimension and variable names match MAKEGRID's ``write_mgrid_nc`` (and
    ESSOS ``MGrid.write``): scalars ``ir/jz/kp/nfp/nextcur/rmin/zmin/rmax/
    zmax``, char ``mgrid_mode(dim_00001)`` and ``coil_group(
    external_coil_groups, stringsize)``, ``raw_coil_cur(external_coils)``,
    and per-group ``br_XXX/bp_XXX/bz_XXX(phi, zee, rad)``.

    Divergence from ESSOS: coil-group labels are blank-padded (MAKEGRID
    style) rather than underscore-padded/centered, ``mgrid_mode`` and
    ``raw_coil_cur`` are taken from ``data`` instead of hard-coded
    ``"N"``/ones, and ``coil_group`` is always written 2-D (ESSOS writes a
    1-D char vector when there is a single group; both forms are accepted by
    :func:`read_mgrid`, ESSOS, and VMEC2000).
    """

    try:
        import netCDF4  # noqa: PLC0415 - optional heavy dependency
    except Exception as exc:  # pragma: no cover - environment-specific
        raise RuntimeError("netCDF4 is required for mgrid writing") from exc

    nextcur = int(data.nextcur)
    stringsize = max(_STRINGSIZE, *(len(s) for s in data.coil_groups)) if nextcur else _STRINGSIZE

    with netCDF4.Dataset(str(path), "w", format="NETCDF3_CLASSIC") as ds:
        ds.createDimension("stringsize", stringsize)
        ds.createDimension("external_coil_groups", nextcur)
        ds.createDimension("dim_00001", 1)
        ds.createDimension("external_coils", nextcur)
        ds.createDimension("rad", int(data.ir))
        ds.createDimension("zee", int(data.jz))
        ds.createDimension("phi", int(data.kp))

        ds.createVariable("ir", "i4")[()] = int(data.ir)
        ds.createVariable("jz", "i4")[()] = int(data.jz)
        ds.createVariable("kp", "i4")[()] = int(data.kp)
        ds.createVariable("nfp", "i4")[()] = int(data.nfp)
        ds.createVariable("nextcur", "i4")[()] = nextcur
        ds.createVariable("rmin", "f8")[()] = float(data.rmin)
        ds.createVariable("rmax", "f8")[()] = float(data.rmax)
        ds.createVariable("zmin", "f8")[()] = float(data.zmin)
        ds.createVariable("zmax", "f8")[()] = float(data.zmax)

        mode = ds.createVariable("mgrid_mode", "S1", ("dim_00001",))
        assign_array(
            mode,
            slice(None),
            np.array([(data.mgrid_mode or "S")[:1].encode()], dtype="S1"),
        )

        cg = ds.createVariable("coil_group", "S1", ("external_coil_groups", "stringsize"))
        labels = np.array(
            [s[:stringsize].ljust(stringsize).encode() for s in data.coil_groups],
            dtype=f"S{stringsize}",
        )
        assign_array(
            cg,
            slice(None),
            labels.view("S1").reshape(nextcur, stringsize),
        )

        raw = ds.createVariable("raw_coil_cur", "f8", ("external_coils",))
        assign_array(
            raw,
            slice(None),
            np.asarray(data.raw_coil_cur, dtype=np.float64),
        )

        for i in range(nextcur):
            tag = f"_{i + 1:03d}"
            for name, arr in (("br", data.br), ("bp", data.bp), ("bz", data.bz)):
                var = ds.createVariable(name + tag, "f8", ("phi", "zee", "rad"))
                assign_array(
                    var,
                    (slice(None), slice(None), slice(None)),
                    np.asarray(arr[i], dtype=np.float64),
                )


#: Pairwise (point x coil-segment) budget for one vmapped Biot-Savart chunk.
#: 4e6 pairs holds the (chunk, segments, 3) float64 intermediate near 100 MB.
_BIOT_SAVART_PAIR_BUDGET = 4_000_000


def _essos_biot_savart_values(field: Any, points: np.ndarray) -> np.ndarray:
    """Batched Cartesian B for an ESSOS ``BiotSavart``-style single-point field.

    ESSOS' ``B`` takes one point, so ``jax.vmap`` supplies the batch axis.
    Chunking keeps the pairwise point-segment intermediate bounded; the two
    chunk shapes ``array_split`` can produce cost at most two compilations.
    Sampling a 96x96x32 grid this way takes ~0.2 s against ~200 s for a
    Python loop over the same 294912 points.
    """
    import jax

    segments = max(1, int(np.asarray(field.coils.gamma).size // 3))
    chunk = max(1, _BIOT_SAVART_PAIR_BUDGET // segments)
    blocks = np.array_split(points, max(1, -(-len(points) // chunk)))
    batched = jax.jit(jax.vmap(field.B))
    return np.concatenate([np.asarray(batched(block)) for block in blocks])


def _cartesian_field_values(field: Any, points: np.ndarray) -> np.ndarray:
    """Evaluate common Cartesian magnetic-field protocols on ``points``.

    Supported inputs are ``callable(points)``, ESSOS-style ``field.B(point)``
    objects, and SIMSOPT-style mutable ``set_points(points); B()`` objects.
    ESSOS' ``B`` is normally a single-point JAX function, so a vector call is
    attempted first; an ESSOS coil field then goes through
    :func:`_essos_biot_savart_values`, and anything else falls back to
    deterministic pointwise sampling.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if hasattr(field, "set_points") and hasattr(field, "B"):
        field.set_points(pts)
        values = field.B()
    else:
        evaluate = field if callable(field) else getattr(field, "B", None)
        if evaluate is None:
            raise TypeError(
                "Cartesian field must be callable, expose B(points), or expose set_points(points) followed by B()"
            )
        try:
            values = evaluate(pts)
            if np.shape(values) != pts.shape:
                raise ValueError("field did not return one vector per point")
        except (TypeError, ValueError, IndexError):
            if hasattr(getattr(field, "coils", None), "gamma"):
                values = _essos_biot_savart_values(field, pts)
            else:
                values = np.stack([np.asarray(evaluate(p), dtype=float) for p in pts])
    out = np.asarray(values, dtype=np.float64)
    if out.shape != pts.shape:
        raise ValueError(f"Cartesian field returned shape {out.shape}; expected {pts.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError("Cartesian field returned non-finite values while tabulating")
    return out


def tabulate_cartesian_field(
    field: Any,
    *,
    rmin: float,
    rmax: float,
    zmin: float,
    zmax: float,
    ir: int,
    jz: int,
    kp: int,
    nfp: int,
    label: str = "direct_biot_savart",
) -> MgridData:
    """Sample a Cartesian field into a one-group MAKEGRID table.

    Toroidal planes cover ``[0, 2*pi/nfp)`` (endpoint excluded), while R and
    Z include both endpoints.  ``field`` may be an ESSOS ``BiotSavart``
    object, a SIMSOPT ``BiotSavart`` object, or a callable returning Cartesian
    ``(Bx, By, Bz)`` vectors.  The result uses ``mgrid_mode='S'`` and unit raw
    current; multiply it with :meth:`MgridField.from_mgrid_data`'s ``extcur``
    when a global scale is wanted.

    Tabulation is intentionally host-side and is performed once before a
    solve.  The returned :class:`MgridField` is JAX differentiable with
    respect to its table values and scale, but the sampling operation itself
    does not retain derivatives with respect to coil geometry.  Use
    :mod:`vmex.core.virtual_casing` with a direct JAX field for coil-shape
    derivatives of the virtual-casing residual.
    """
    ir, jz, kp, nfp = int(ir), int(jz), int(kp), int(nfp)
    if ir < 2 or jz < 2 or kp < 1 or nfp < 1:
        raise ValueError("ir and jz must be >=2; kp and nfp must be >=1")
    if not (float(rmax) > float(rmin) and float(zmax) > float(zmin)):
        raise ValueError("mgrid bounds require rmax>rmin and zmax>zmin")

    r = np.linspace(float(rmin), float(rmax), ir)
    z = np.linspace(float(zmin), float(zmax), jz)
    phi = np.arange(kp, dtype=float) * (2.0 * np.pi / (nfp * kp))
    pp, zz, rr = np.meshgrid(phi, z, r, indexing="ij")
    xyz = np.stack((rr * np.cos(pp), rr * np.sin(pp), zz), axis=-1)
    bxyz = _cartesian_field_values(field, xyz.reshape(-1, 3)).reshape(kp, jz, ir, 3)
    bx, by, bz = np.moveaxis(bxyz, -1, 0)
    br = bx * np.cos(pp) + by * np.sin(pp)
    bp = -bx * np.sin(pp) + by * np.cos(pp)
    return MgridData(
        rmin=float(rmin),
        rmax=float(rmax),
        zmin=float(zmin),
        zmax=float(zmax),
        ir=ir,
        jz=jz,
        kp=kp,
        nfp=nfp,
        nextcur=1,
        mgrid_mode="S",
        coil_groups=(str(label),),
        raw_coil_cur=(1.0,),
        br=br[None, ...],
        bp=bp[None, ...],
        bz=bz[None, ...],
    )


def _interpolate_bfield(
    br: Any,
    bp: Any,
    bz: Any,
    *,
    extcur: Any,
    r: Any,
    phi: Any,
    z: Any,
    rmin: float,
    rmax: float,
    zmin: float,
    zmax: float,
    nfp: int,
) -> tuple[Any, Any, Any]:
    """Extcur-weighted trilinear interpolation of ``(nextcur, kp, jz, ir)`` tables.

    Pure jnp; R and Z are clamped to the grid, phi is periodic with period
    ``2*pi/nfp``.  Ported unchanged (modulo the vmec_kv sampling path, which
    belongs to the NESTOR becoil driver, not the generic field) from the
    legacy ``vmex.external_fields.mgrid_jax.interpolate_mgrid_bfield_jax``.
    """

    shape = tuple(jnp.shape(br))
    _, kp, jz, ir = (int(v) for v in shape)
    rr, pp, zz = jnp.broadcast_arrays(jnp.asarray(r), jnp.asarray(phi), jnp.asarray(z))
    out_shape = rr.shape
    r_flat = jnp.clip(jnp.reshape(rr, (-1,)), float(rmin), float(rmax))
    z_flat = jnp.clip(jnp.reshape(zz, (-1,)), float(zmin), float(zmax))

    fr = (r_flat - float(rmin)) * ((ir - 1) / (float(rmax) - float(rmin)))
    fz = (z_flat - float(zmin)) * ((jz - 1) / (float(zmax) - float(zmin)))
    i0 = jnp.clip(jnp.floor(fr).astype(jnp.int32), 0, ir - 2)
    j0 = jnp.clip(jnp.floor(fz).astype(jnp.int32), 0, jz - 2)
    i1 = i0 + 1
    j1 = j0 + 1
    wr = fr - i0
    wz = fz - j0

    period = (2.0 * jnp.pi) / max(1, int(nfp))
    phi_flat = jnp.mod(jnp.reshape(pp, (-1,)), period)
    fk = phi_flat * (kp / period)
    k_floor = jnp.floor(fk)
    k0 = k_floor.astype(jnp.int32) % kp
    k1 = (k0 + 1) % kp
    wk = fk - k_floor

    w0r = 1.0 - wr
    w0z = 1.0 - wz
    w0k = 1.0 - wk
    cur = jnp.reshape(jnp.asarray(extcur), (-1, 1))

    def interp_one(field: Any) -> Any:
        f = jnp.asarray(field)
        v000 = f[:, k0, j0, i0]
        v001 = f[:, k0, j0, i1]
        v010 = f[:, k0, j1, i0]
        v011 = f[:, k0, j1, i1]
        v100 = f[:, k1, j0, i0]
        v101 = f[:, k1, j0, i1]
        v110 = f[:, k1, j1, i0]
        v111 = f[:, k1, j1, i1]
        c00 = v000 * w0r + v001 * wr
        c01 = v010 * w0r + v011 * wr
        c10 = v100 * w0r + v101 * wr
        c11 = v110 * w0r + v111 * wr
        c0 = c00 * w0z + c01 * wz
        c1 = c10 * w0z + c11 * wz
        c = c0 * w0k + c1 * wk
        return jnp.reshape(jnp.sum(cur * c, axis=0), out_shape)

    return interp_one(br), interp_one(bp), interp_one(bz)


def _catmull_rom_weights(t: Any) -> Any:
    """Weights of the nodes ``-1, 0, 1, 2`` at cell fraction ``t``, shape ``(4, n)``."""
    t2, t3 = t * t, t * t * t
    return jnp.stack((-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0,
                      -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2))


def _interpolate_bfield_cubic(
    br: Any,
    bp: Any,
    bz: Any,
    *,
    extcur: Any,
    r: Any,
    phi: Any,
    z: Any,
    rmin: float,
    rmax: float,
    zmin: float,
    zmax: float,
    nfp: int,
) -> tuple[Any, Any, Any]:
    """Extcur-weighted tricubic (Catmull-Rom) interpolation of the mgrid tables.

    Same contract as :func:`_interpolate_bfield`.  Each axis uses the cubic
    Hermite interpolant with centred-difference node slopes on a four-node
    stencil (64 nodes per point), so the field is continuously differentiable
    and its error is third order in the grid spacing, against second order
    for the value and a first-order, cell-wise constant gradient in the
    trilinear kernel.  In the first and last R and Z cells the stencil repeats
    the edge node, a one-sided slope.  phi is periodic.
    """

    shape = tuple(jnp.shape(br))
    _, kp, jz, ir = (int(v) for v in shape)
    rr, pp, zz = jnp.broadcast_arrays(jnp.asarray(r), jnp.asarray(phi), jnp.asarray(z))
    out_shape = rr.shape
    offsets = jnp.arange(-1, 3)[:, None]

    def axis(coordinate: Any, lo: float, hi: float, n: int) -> tuple[Any, Any]:
        f = (jnp.clip(jnp.reshape(coordinate, (-1,)), lo, hi) - lo) * ((n - 1) / (hi - lo))
        i0 = jnp.clip(jnp.floor(f).astype(jnp.int32), 0, n - 2)
        return jnp.clip(i0[None] + offsets, 0, n - 1), _catmull_rom_weights(f - i0)

    i, wr = axis(rr, float(rmin), float(rmax), ir)
    j, wz = axis(zz, float(zmin), float(zmax), jz)
    period = (2.0 * jnp.pi) / max(1, int(nfp))
    fk = jnp.mod(jnp.reshape(pp, (-1,)), period) * (kp / period)
    k_floor = jnp.floor(fk)
    k = (k_floor.astype(jnp.int32)[None] + offsets) % kp
    wk = _catmull_rom_weights(fk - k_floor)
    cur = jnp.reshape(jnp.asarray(extcur), (-1, 1))

    def interp_one(field: Any) -> Any:
        f = jnp.asarray(field)
        total = 0.0
        for a in range(4):
            for b in range(4):
                row = f[:, k[a][None], j[b][None], i]  # (nextcur, 4, n) along R
                total = total + (wk[a] * wz[b]) * jnp.sum(row * wr[None], axis=1)
        return jnp.reshape(jnp.sum(cur * total, axis=0), out_shape)

    return interp_one(br), interp_one(bp), interp_one(bz)


@dataclass(frozen=True)
class MgridField:
    """Extcur-scaled trilinear mgrid field ``B(r, phi, z)`` (pure JAX).

    A pytree: the field tables and ``extcur`` are differentiable leaves;
    grid extents and ``nfp`` are static metadata, so instances can flow
    through ``jax.jit``/``jax.grad`` (differentiable w.r.t. field values and
    ``extcur`` everywhere, and w.r.t. coordinates away from cell boundaries).

    VMEC2000 counterpart: ``becoil`` in ``Sources/NESTOR_vacuum/mgrid_mod.f``
    (which samples the kp planes directly; this class interpolates
    periodically in phi, matching the legacy generic path).

    ``order`` selects trilinear (``1``, the default and the kernel every solve
    and parity test uses) or tricubic (``3``) interpolation.  The tricubic
    field is continuously differentiable, which is what a guiding-centre or
    field-line integrator needs from ``grad B``; on the HSX 2.5 mm mgrid it
    cuts the median error of ``grad |B|`` inside the plasma from 7.7e-3 to
    9.0e-4 against a direct Biot-Savart sum, at eight times the gathers.
    On the Landreman-Paul QA coils (181x201x64 table) it cuts the field error
    inside the plasma from rms 1.8e-5 (max 1.1e-4) to 8e-8.  The trilinear
    field is only C0, so a free-boundary solve on a coarse table can land on
    distinct converged boundaries (7 mm apart on a 1 cm tokamak table).  The
    CTH-like free-boundary deck converges in the same iterations with either
    kernel, 12% slower tricubic; trilinear stays the default because it is
    the VMEC2000 parity kernel.  :meth:`from_input` builds a deck's field at
    either order.
    """

    br: Any
    bp: Any
    bz: Any
    extcur: Any
    rmin: float
    rmax: float
    zmin: float
    zmax: float
    nfp: int
    order: int = 1

    def __post_init__(self) -> None:
        if self.order not in (1, 3):
            raise ValueError(f"order must be 1 (trilinear) or 3 (tricubic), got {self.order!r}")

    @classmethod
    def from_mgrid_data(cls, data: MgridData, extcur: Any | None = None, *,
                        order: int = 1) -> "MgridField":
        """Build a field from :class:`MgridData`; the default is the file's own field.

        ``extcur`` multiplies each group's table.  The default reproduces the
        currents the file was computed with: ``raw_coil_cur`` for a
        per-ampere (mode ``S``) table, and one for a mode ``R``/``N`` table,
        which already carries its currents.  To solve a *deck*, pass the
        deck's ``EXTCUR`` (VMEC2000 multiplies every table by it, in every
        mode) or use :meth:`from_input` / the solver's ``mgrid_path`` argument;
        otherwise the input's ``EXTCUR`` is silently ignored.
        """

        cur = _file_currents(data.mgrid_mode, data.raw_coil_cur) if extcur is None else extcur
        cur_arr = jnp.atleast_1d(jnp.asarray(cur, dtype=jnp.float64)).reshape(-1)
        if int(cur_arr.shape[0]) != int(data.nextcur):
            raise ValueError(f"extcur length {int(cur_arr.shape[0])} does not match nextcur {data.nextcur}")
        return cls(
            br=jnp.asarray(data.br),
            bp=jnp.asarray(data.bp),
            bz=jnp.asarray(data.bz),
            extcur=cur_arr,
            rmin=float(data.rmin),
            rmax=float(data.rmax),
            zmin=float(data.zmin),
            zmax=float(data.zmax),
            nfp=int(data.nfp),
            order=int(order),
        )

    @classmethod
    def from_file(cls, path: str | Path, extcur: Any | None = None, *,
                  sum_groups: bool = False, order: int = 1) -> "MgridField":
        """Read ``path`` (raising :class:`MgridNotFoundError` if missing) and build a field.

        ``sum_groups`` sums the groups at ``extcur`` while reading (see
        :func:`read_mgrid`); the field's ``extcur`` is then a single unit scale.
        ``order`` selects the interpolant (1 trilinear, 3 tricubic).
        """

        if sum_groups:
            return cls.from_mgrid_data(read_mgrid(path, sum_groups=True, extcur=extcur),
                                       order=order)
        return cls.from_mgrid_data(read_mgrid(path), extcur=extcur, order=order)

    @classmethod
    def from_input(cls, inp: Any, mgrid_path: str | Path | None = None, *,
                   order: int = 1) -> "MgridField":
        """The field a deck solves with: ``inp.mgrid_file`` (or ``mgrid_path``) at ``EXTCUR``.

        Applies the deck scaling of the solver's ``mgrid_path`` argument
        (``EXTCUR`` multiplies each group's table as in VMEC2000's
        ``read_mgrid``, missing entries zero; a nonzero entry beyond the mgrid's
        coil groups raises :class:`~vmex.core.errors.VmecInputError`, see
        :func:`deck_extcur`), so ``solve_free_boundary(inp,
        external_field=MgridField.from_input(inp, order=3))`` solves the deck
        with the tricubic interpolant.
        """

        data = read_mgrid(Path(str(mgrid_path or inp.mgrid_file)).expanduser())
        return cls.from_mgrid_data(data, extcur=deck_extcur(inp.extcur, data), order=order)

    @classmethod
    def from_cartesian_field(
        cls,
        field: Any,
        *,
        rmin: float,
        rmax: float,
        zmin: float,
        zmax: float,
        ir: int,
        jz: int,
        kp: int,
        nfp: int,
        scale: float = 1.0,
        label: str = "direct_biot_savart",
        order: int = 1,
    ) -> "MgridField":
        """Tabulate an ESSOS/SIMSOPT/callable Cartesian field for a solve.

        ``order`` selects the interpolant (1 trilinear, 3 tricubic).
        """
        data = tabulate_cartesian_field(
            field,
            rmin=rmin,
            rmax=rmax,
            zmin=zmin,
            zmax=zmax,
            ir=ir,
            jz=jz,
            kp=kp,
            nfp=nfp,
            label=label,
        )
        return cls.from_mgrid_data(data, extcur=jnp.asarray([scale]), order=order)

    @classmethod
    def from_coils(
        cls,
        coils: Any,
        *,
        rmin: float | None = None,
        rmax: float | None = None,
        zmin: float | None = None,
        zmax: float | None = None,
        ir: int = 96,
        jz: int = 96,
        kp: int = 32,
        nfp: int | None = None,
        margin: float = 0.1,
        scale: float = 1.0,
        label: str = "essos_coils",
        order: int = 1,
    ) -> "MgridField":
        """Tabulate an ESSOS coil set's Biot-Savart field for a free-boundary solve.

        This is the ESSOS-to-vmex seam: vmex keeps no coil code, and its
        free-boundary solver consumes only an external field, so a coil set
        enters through one tabulation.  ``coils`` is an
        :class:`essos.coils.Coils` or an already-built
        :class:`essos.fields.BiotSavart`; the result is the same in-memory
        :class:`MgridField` the mgrid-file lane produces, ready for
        ``solve_free_boundary(inp, external_field=...)``.

        Each unset bound defaults to the coil bounding box grown by
        ``margin`` (a modular coil set encloses its plasma), and ``nfp``
        defaults to the coil set's own period count.  Pass bounds explicitly
        to bracket the plasma more tightly than the coils do.  ``order``
        selects the interpolant: 1 (trilinear) for a free-boundary solve, 3
        (tricubic, continuously differentiable) for guiding-center tracing,
        which needs grad B.

        Tabulation is host-side and does not retain coil-shape derivatives;
        :meth:`from_parameterized_cartesian_field` is the differentiable
        route.
        """
        from .._compat import require_optional

        require_optional("essos", "coil fields")
        try:
            from essos.fields import BiotSavart
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "MgridField.from_coils requires ESSOS (`pip install essos`)"
            ) from exc

        field = coils if hasattr(coils, "B") else BiotSavart(coils)
        geometry = getattr(field, "coils", coils)
        gamma = np.asarray(geometry.gamma, dtype=np.float64).reshape(-1, 3)
        radius = np.hypot(gamma[:, 0], gamma[:, 1])
        height = gamma[:, 2]
        rpad = float(margin) * float(radius.max() - radius.min()) + 1.0e-9
        zpad = float(margin) * float(height.max() - height.min()) + 1.0e-9
        return cls.from_cartesian_field(
            field,
            rmin=max(1.0e-2, float(radius.min()) - rpad) if rmin is None else float(rmin),
            rmax=float(radius.max()) + rpad if rmax is None else float(rmax),
            zmin=float(height.min()) - zpad if zmin is None else float(zmin),
            zmax=float(height.max()) + zpad if zmax is None else float(zmax),
            ir=int(ir), jz=int(jz), kp=int(kp),
            nfp=int(geometry.nfp) if nfp is None else int(nfp),
            scale=scale, label=label, order=order,
        )

    @classmethod
    def from_parameterized_cartesian_field(
        cls,
        field: Any,
        parameters: Any,
        *,
        rmin: float,
        rmax: float,
        zmin: float,
        zmax: float,
        ir: int,
        jz: int,
        kp: int,
        nfp: int,
        scale: Any = 1.0,
    ) -> "MgridField":
        """Differentiably tabulate ``field(parameters, xyz)`` on an mgrid.

        Unlike :meth:`from_cartesian_field`, this path stays in JAX, so a
        free-boundary residual retains derivatives with respect to coil shape
        and current parameters. ``field`` must return one Cartesian vector per
        point in an ``(n, 3)`` array.
        """
        ir, jz, kp, nfp = int(ir), int(jz), int(kp), int(nfp)
        if ir < 2 or jz < 2 or kp < 1 or nfp < 1:
            raise ValueError("ir and jz must be >=2; kp and nfp must be >=1")
        if not (float(rmax) > float(rmin) and float(zmax) > float(zmin)):
            raise ValueError("mgrid bounds require rmax>rmin and zmax>zmin")

        r = jnp.linspace(float(rmin), float(rmax), ir)
        z = jnp.linspace(float(zmin), float(zmax), jz)
        phi = jnp.arange(kp) * (2.0 * jnp.pi / (nfp * kp))
        pp, zz, rr = jnp.meshgrid(phi, z, r, indexing="ij")
        xyz = jnp.stack((rr * jnp.cos(pp), rr * jnp.sin(pp), zz), axis=-1)
        bxyz = jnp.asarray(field(parameters, xyz.reshape((-1, 3))))
        if bxyz.shape != (kp * jz * ir, 3):
            raise ValueError(
                f"Cartesian field returned shape {bxyz.shape}; expected {(kp * jz * ir, 3)}")
        bx, by, bz = jnp.moveaxis(bxyz.reshape((kp, jz, ir, 3)), -1, 0)
        br = bx * jnp.cos(pp) + by * jnp.sin(pp)
        bp = -bx * jnp.sin(pp) + by * jnp.cos(pp)
        return cls(
            br=br[None], bp=bp[None], bz=bz[None],
            extcur=jnp.atleast_1d(jnp.asarray(scale)),
            rmin=float(rmin), rmax=float(rmax), zmin=float(zmin),
            zmax=float(zmax), nfp=nfp)

    def b_cyl(self, r: Any, phi: Any, z: Any) -> tuple[Any, Any, Any]:
        """Return ``(B_r, B_phi, B_z)`` at cylindrical points (broadcastable)."""

        kernel = _interpolate_bfield_cubic if self.order == 3 else _interpolate_bfield
        return kernel(
            self.br,
            self.bp,
            self.bz,
            extcur=self.extcur,
            r=r,
            phi=phi,
            z=z,
            rmin=self.rmin,
            rmax=self.rmax,
            zmin=self.zmin,
            zmax=self.zmax,
            nfp=self.nfp,
        )

    def __call__(self, r: Any, phi: Any, z: Any) -> tuple[Any, Any, Any]:
        """Alias for :meth:`b_cyl`."""

        return self.b_cyl(r, phi, z)


# Pytree registration: field tables and extcur are leaves, geometry is static.
jax.tree_util.register_dataclass(
    MgridField,
    data_fields=["br", "bp", "bz", "extcur"],
    meta_fields=["rmin", "rmax", "zmin", "zmax", "nfp", "order"],
)

__all__ = [
    "MgridData",
    "MgridField",
    "read_mgrid",
    "tabulate_cartesian_field",
    "write_mgrid",
]
