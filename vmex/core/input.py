"""VMEC input handling: the ``&INDATA`` namelist and structured JSON.

VMEC2000 counterparts: ``LIBSTELL/Sources/Modules/vmec_input.f``
(``read_indata_namelist``: variable set and defaults) and ``readin.f``
(post-read normalizations).  The JSON schema follows the C++ VMEC reimplementation
(``vmecpp.VmecInput``): identical key names, boundary coefficients as sparse
``{"m": int, "n": int, "value": float}`` lists, dense axis arrays, and
``adiabatic_index`` accepted as an alias for ``gamma``.

:class:`VmecInput` is a frozen dataclass holding the INDATA content this code
base actually consumes, with VMEC2000 defaults.  Parsing is host-side NumPy
code (nothing here needs JAX).  Controls which would change the mathematical
problem or iteration contract but are not implemented are rejected by
:class:`UnsupportedInputModeError`; they are never silently converted into an
ordinary fixed-/free-boundary solve.

Normalizations applied on construction (all from VMEC2000):

* ``read_indata_namelist``: ``raxis_s[0] = 0`` and ``zaxis_s[0] = 0``; the
  obsolete ``RAXIS``/``ZAXIS`` arrays override ``RAXIS_CC``/``ZAXIS_CS`` where
  nonzero; ``niter_array`` falls back to ``NITER`` when absent.
* ``readin.f``: the explicit legacy ``NS_ARRAY(1)=0`` form expands to
  ``[max(3, NSIN), 31]``; ``lfreeb`` is forced ``False`` when
  ``mgrid_file == 'NONE'``; ``nvacskip <= 0`` falls back to ``nfp``.
* Boundary coefficients outside ``|n| <= ntor``, ``0 <= m < mpol`` are
  dropped (VMEC2000 reads them into oversized arrays but never uses them).

Index conventions: ``rbc/zbs/rbs/zbc`` are dense 2D arrays of shape
``(2*ntor + 1, mpol)`` indexed ``[n + ntor, m]``, i.e. ``rbc[n + ntor, m]``
is the INDATA coefficient ``RBC(n, m)``.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field as dataclass_field, fields, replace
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np

__all__ = ["UnsupportedInputModeError", "VmecInput"]

Scalar = Union[str, bool, int, float]
IndexComponent = Union[int, slice]

# Declared VMEC2000 namelist bounds for arrays consumed by VMEX or inspected
# by the active-mode classifier.  Bounds are inclusive and ordered exactly as
# in Fortran; the first subscript therefore varies fastest during namelist
# sequence association.  vmec_input.f uses ntord=101, mpol1d=100,
# ndatafmax=101, and nigroup=300.
_INDATA_ARRAY_BOUNDS: dict[str, tuple[tuple[int, int], ...]] = {
    "NS_ARRAY": ((1, 100),),
    "NITER_ARRAY": ((1, 100),),
    "FTOL_ARRAY": ((1, 100),),
    "APHI": ((1, 20),),
    **{name: ((0, 20),) for name in ("AM", "AI", "AC", "AH", "AT")},
    **{
        name: ((1, 101),)
        for name in (
            "AM_AUX_S", "AM_AUX_F", "AI_AUX_S", "AI_AUX_F",
            "AC_AUX_S", "AC_AUX_F", "AH_AUX_S", "AH_AUX_F",
            "AT_AUX_S", "AT_AUX_F", "PSA", "PFA", "ISA", "IFA",
        )
    },
    **{
        name: ((0, 101),)
        for name in (
            "RAXIS", "ZAXIS", "RAXIS_CC", "RAXIS_CS",
            "ZAXIS_CC", "ZAXIS_CS",
        )
    },
    **{
        name: ((-101, 101), (0, 100))
        for name in ("RBC", "ZBS", "RBS", "ZBC")
    },
    "EXTCUR": ((1, 300),),
    "BOOZ_SURFACES": ((1, 10001),),
}


# VMEC2000 Krylov solvers for the 2-D preconditioned step (readin.f itype_precon);
# VMEX solves that step with matrix-free GMRES for all of them.
_KRYLOV_PRECON_TYPES = frozenset({"CG", "GMRES", "GMRESR", "TFQMR"})


class UnsupportedInputModeError(ValueError):
    """An input requests semantics which VMEX does not implement.

    ``code`` is a stable, value-free diagnostic code suitable for the
    privacy-preserving input checker.  ``control`` names the INDATA/JSON
    control without echoing its value or any equilibrium data.
    """

    def __init__(self, code: str, control: str, reason: str):
        self.code = str(code)
        self.control = str(control)
        self.reason = str(reason)
        super().__init__(f"{self.control}: {self.reason}")

# ---------------------------------------------------------------------------
# Tolerant Fortran-namelist tokenizer (targeted at VMEC &INDATA files)
# ---------------------------------------------------------------------------

_ASSIGN_RE = re.compile(r"(?P<key>[A-Za-z_]\w*(?:\([^\)]*\))?)\s*=", re.MULTILINE)
_REPEAT_RE = re.compile(r"^(?P<count>\d+)\*(?P<value>.*)$")
_BOOL_TRUE = {"T", ".T.", ".TRUE.", "TRUE"}
_BOOL_FALSE = {"F", ".F.", ".FALSE.", "FALSE"}

# Complete &INDATA name inventory from
# STELLOPT/LIBSTELL/Sources/Modules/vmec_input.f, plus the documented VMEX
# Boozer post-processing extension.  Values may be supported, explicitly
# rejected when active, or accepted as output-only compatibility controls;
# an unclassified spelling is always an input error.
_KNOWN_INDATA_NAMES = {
    "MGRID_FILE", "TIME_SLICE", "NFP", "NCURR", "NSIN", "NITER", "NSTEP",
    "NVACSKIP", "DELT", "FTOL", "GAMMA", "BLOAT", "AM", "AI", "AC", "APHI",
    "PCURR_TYPE", "PMASS_TYPE", "PIOTA_TYPE",
    "AM_AUX_S", "AM_AUX_F", "AI_AUX_S", "AI_AUX_F", "AC_AUX_S", "AC_AUX_F",
    "AH", "AT", "BCRIT", "PH_TYPE", "AH_AUX_S", "AH_AUX_F",
    "PT_TYPE", "AT_AUX_S", "AT_AUX_F",
    "RBC", "ZBS", "RBS", "ZBC", "SPRES_PED", "PRES_SCALE",
    "RAXIS_CC", "ZAXIS_CS", "RAXIS_CS", "ZAXIS_CC", "RAXIS", "ZAXIS",
    "MPOL", "NTOR", "NTHETA", "NZETA", "MFILTER_FBDY", "NFILTER_FBDY",
    "NITER_ARRAY", "PRE_NITER", "NS_ARRAY", "FTOL_ARRAY", "TCON0",
    "PRECON_TYPE", "PREC2D_THRESHOLD", "CURTOR", "SIGMA_CURRENT", "EXTCUR",
    "OMP_NUM_THREADS", "PHIEDGE",
    "PSA", "PFA", "ISA", "IFA", "IMATCH_PHIEDGE", "IOPT_RAXIS",
    "TENSI", "TENSP", "MSEANGLE_OFFSET", "MSEANGLE_OFFSETM", "IMSE",
    "ISNODES", "RSTARK", "DATASTARK", "SIGMA_STARK", "ITSE", "IPNODES",
    "PRESFAC", "PRES_OFFSET", "RTHOM", "DATATHOM", "SIGMA_THOM", "PHIDIAM",
    "SIGMA_DELPHID", "TENSI2", "FPOLYI", "NFLXS", "INDXFLX", "DSIOBT",
    "SIGMA_FLUX", "NBFLD", "INDXBFLD", "BBC", "SIGMA_B", "LPOFR",
    "LFORBAL", "LFREEB", "LMOVE_AXIS", "LRECON", "LMAC", "LMOVIE",
    "LASYM", "LEDGE_DUMP", "LSPECTRUM_DUMP", "LOPTIM", "LRFP",
    "LOLDOUT", "LWOUTTXT", "LDIAGNO", "LFULL3D1OUT",
    "MAX_MAIN_ITERATIONS", "LGIVEUP", "FGIVEUP", "LBSUBS", "TRIP3D_FILE",
    "LNYQUIST", "TVOLUME", "LVOLUME_RFIX",
    # VMEX post-processing spellings found in the repository's input decks.
    "LBOOZ", "MBOOZ", "NBOOZ", "BOOZ_SURFACES",
    # VMEX extension: hot restart from a wout file (no VMEC2000 equivalent).
    "RESTART_WOUT",
    # educational_VMEC: 1 selects NESTOR, 2 its alternative vacuum solver.
    "VAC_1_2",
    # VMEX extension: free-boundary position control (see core/position_control.py).
    "LPOSITION_CONTROL", "POSITION_TARGET", "POSITION_INTERVAL",
    "POSITION_GAIN", "POSITION_NMAX",
    # VMEX extension: three-term free boundary (see core/freeboundary_three_terms.py).
    "LTHREE_TERMS",
}

def _strip_fortran_comments(line: str) -> str:
    """Remove ``!`` comments outside single- or double-quoted strings."""
    out: List[str] = []
    quote: str | None = None
    i = 0
    while i < len(line):
        ch = line[i]
        if quote is not None:
            out.append(ch)
            if ch == quote:
                # Fortran escapes a quote by doubling it inside the same
                # character literal.
                if i + 1 < len(line) and line[i + 1] == quote:
                    out.append(line[i + 1])
                    i += 2
                    continue
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            out.append(ch)
        elif ch == "!":
            break
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _split_unquoted_whitespace(field: str) -> List[str]:
    """Split one comma field on whitespace outside character literals."""
    tokens: List[str] = []
    buf: List[str] = []
    quote: str | None = None
    i = 0
    while i < len(field):
        ch = field[i]
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                if i + 1 < len(field) and field[i + 1] == quote:
                    buf.append(field[i + 1])
                    i += 2
                    continue
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch in " \t\r\n":
            if buf:
                tokens.append("".join(buf))
                buf = []
        else:
            buf.append(ch)
        i += 1
    if buf:
        tokens.append("".join(buf))
    return tokens


def _tokenize_values(chunk: str) -> List[str | None]:
    """Tokenize list-directed namelist values, preserving null positions.

    A null field (``A=1,,3``) advances the target array position without
    changing its initialized value.  ``r*`` is the corresponding repeated
    null form.  A final comma terminates a list and is not itself a null.
    """
    fields: List[str] = []
    buf: List[str] = []
    quote: str | None = None
    i = 0
    stripped = chunk.strip()
    while i < len(stripped):
        ch = stripped[i]
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                # The next identical quote is an escaped literal character,
                # not the end of the string.
                if i + 1 < len(stripped) and stripped[i + 1] == quote:
                    buf.append(stripped[i + 1])
                    i += 2
                    continue
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == ",":
            fields.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    fields.append("".join(buf))

    raw: List[str | None] = []
    for field_index, field in enumerate(fields):
        pieces = _split_unquoted_whitespace(field)
        if pieces:
            raw.extend(pieces)
        elif field_index < len(fields) - 1:
            raw.append(None)

    # Expand Fortran repeat syntax like ``11*0.0`` and repeated nulls ``3*``.
    out: List[str | None] = []
    for tok in raw:
        if tok is None:
            out.append(None)
            continue
        m = _REPEAT_RE.match(tok)
        if m:
            count = int(m.group("count"))
            if count <= 0:
                raise ValueError("Fortran repeat count must be positive")
            value = m.group("value").strip()
            out.extend(([value] if value else [None]) * count)
        else:
            out.append(tok)
    return out


def _parse_scalar(tok: str) -> Scalar:
    """Parse one token: quoted string, logical, integer, or (D-exponent) float."""
    tok = tok.strip()
    for quote in ("'", '"'):
        if len(tok) >= 2 and tok[0] == quote and tok[-1] == quote:
            return tok[1:-1].replace(quote * 2, quote).strip()
    up = tok.upper()
    if up in _BOOL_TRUE:
        return True
    if up in _BOOL_FALSE:
        return False
    if re.fullmatch(r"[+-]?\d+", tok):
        return int(tok)
    try:
        return float(tok.replace("D", "E").replace("d", "E"))
    except ValueError:
        return tok


def _parse_key(key: str) -> Tuple[str, Tuple[IndexComponent, ...] | None]:
    """Split a namelist key into its name and scalar/section designator.

    A bare key returns ``None``.  Fortran triplets, including ``KEY(:)``,
    retain their inclusive upper bound in a :class:`slice`; they are expanded
    against the declared VMEC2000 bounds after tokenization.
    """
    key = key.strip()
    if "(" not in key:
        return key.upper(), None
    base, rest = key.split("(", 1)
    rest = rest.rstrip(")")
    components: list[IndexComponent] = []
    for component in rest.split(","):
        component = component.strip()
        if ":" not in component:
            components.append(int(component))
            continue
        parts = component.split(":")
        if len(parts) not in (2, 3):
            raise ValueError(f"invalid namelist array section: {key}")
        start = int(parts[0]) if parts[0].strip() else None
        stop = int(parts[1]) if parts[1].strip() else None
        step = int(parts[2]) if len(parts) == 3 and parts[2].strip() else 1
        if step == 0:
            raise ValueError(f"zero stride in namelist array section: {key}")
        components.append(slice(start, stop, step))
    return base.upper(), tuple(components)


def _fortran_positions(
    name: str,
    designator: Tuple[IndexComponent, ...] | None,
    value_count: int,
) -> list[tuple[int, ...]]:
    """Expand one array assignment in Fortran namelist element order."""
    bounds = _INDATA_ARRAY_BOUNDS.get(name)
    if bounds is None:
        if designator is None:
            raise ValueError(f"array bounds unavailable for INDATA variable {name}")
        if any(isinstance(component, slice) for component in designator):
            raise ValueError(f"array bounds unavailable for INDATA section {name}")
        # Explicit scalar subscripts remain usable for compatibility-only
        # arrays whose compile-time extents do not affect the VMEX solve.
        if value_count != 1:
            raise ValueError(
                f"multivalue starting-element assignment needs declared bounds: {name}"
            )
        return [tuple(int(component) for component in designator)]

    rank = len(bounds)
    if designator is None:
        designator = tuple(slice(None, None, 1) for _ in bounds)
    if len(designator) != rank:
        raise ValueError(
            f"wrong number of subscripts for {name}: expected {rank}, "
            f"got {len(designator)}"
        )

    if all(not isinstance(component, slice) for component in designator):
        start = tuple(int(component) for component in designator)
        sizes = [upper - lower + 1 for lower, upper in bounds]
        offset = 0
        stride = 1
        for component, (lower, upper), size in zip(
            start, bounds, sizes, strict=True
        ):
            if not lower <= component <= upper:
                raise ValueError(f"array subscript outside declared bounds: {name}")
            offset += (component - lower) * stride
            stride *= size
        if offset + value_count > stride:
            raise ValueError(f"too many values for namelist array assignment: {name}")
        positions: list[tuple[int, ...]] = []
        for linear in range(offset, offset + value_count):
            remainder = linear
            position: list[int] = []
            for (lower, _upper), size in zip(bounds, sizes, strict=True):
                position.append(lower + remainder % size)
                remainder //= size
            positions.append(tuple(position))
        return positions

    axes: list[list[int]] = []
    for component, (lower, upper) in zip(designator, bounds, strict=True):
        if not isinstance(component, slice):
            value = int(component)
            if not lower <= value <= upper:
                raise ValueError(f"array subscript outside declared bounds: {name}")
            axes.append([value])
            continue
        step = 1 if component.step is None else int(component.step)
        start = (
            lower if step > 0 else upper
        ) if component.start is None else int(component.start)
        stop = (
            upper if step > 0 else lower
        ) if component.stop is None else int(component.stop)
        if not lower <= start <= upper or not lower <= stop <= upper:
            raise ValueError(f"array section outside declared bounds: {name}")
        exclusive = stop + (1 if step > 0 else -1)
        axes.append(list(range(start, exclusive, step)))

    positions = [
        tuple(reversed(position))
        for position in product(*reversed(axes))
    ]
    if value_count > len(positions):
        raise ValueError(f"too many values for namelist array section: {name}")
    return positions[:value_count]


def _find_assignments(text: str) -> List[re.Match[str]]:
    """Find namelist assignments outside quoted character literals."""
    matches: List[re.Match[str]] = []
    quote: str | None = None
    i = 0
    while i < len(text):
        ch = text[i]
        if quote is not None:
            if ch == quote:
                if i + 1 < len(text) and text[i + 1] == quote:
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        match = _ASSIGN_RE.match(text, i)
        if match is not None and (
            i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")
        ):
            matches.append(match)
            i = match.end()
            continue
        i += 1
    return matches


_LEGACY_END_RE = re.compile(r"[&$]\s*END\b", flags=re.IGNORECASE)


def _namelist_end(text: str, start: int) -> int | None:
    """Index of the first unquoted ``/`` (or legacy ``&END``/``$END``) after ``start``.

    Fortran ends a namelist group there, also mid-line after the last value;
    ``!`` comments and quoted strings are skipped.
    """
    i, quote = start, None
    while i < len(text):
        ch = text[i]
        if quote is not None:
            quote = None if ch == quote else quote
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "!":
            newline = text.find("\n", i)
            if newline < 0:
                return None
            i = newline
        elif ch == "/" or (ch in "&$" and _LEGACY_END_RE.match(text, i)):
            return i
        i += 1
    return None


def _read_indata_text(text: str) -> tuple[Dict[str, List[Scalar]], Dict[str, Dict[Tuple[int, ...], Scalar]]]:
    """Parse and sequentially replay the ``&INDATA`` block.

    Returns ``(scalars, indexed)`` where ``scalars`` maps upper-case names to
    their final scalar token and ``indexed`` contains the final value of every
    explicitly assigned array element.  Replaying assignments in source order
    reproduces Fortran overlay semantics for repeated dense/indexed writes.
    """
    # The group name opens a line; "&INDATA" inside a "!" comment does not count.
    m_start = re.search(r"^[ \t]*&\s*INDATA\b", text, flags=re.IGNORECASE | re.MULTILINE)
    if not m_start:
        raise ValueError("no &INDATA namelist found")
    end = _namelist_end(text, m_start.end())
    if end is None:
        raise ValueError("no terminating '/' for &INDATA")
    block = text[m_start.end(): end]
    cleaned = "\n".join(_strip_fortran_comments(ln) for ln in block.splitlines())

    scalars: Dict[str, List[Scalar]] = {}
    indexed: Dict[str, Dict[Tuple[int, ...], Scalar]] = {}
    matches = _find_assignments(cleaned)
    for i, m in enumerate(matches):
        name, idx = _parse_key(m.group("key"))
        val_end = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned)
        chunk = cleaned[m.end(): val_end].strip()
        values = _tokenize_values(chunk)
        if not values:
            continue
        is_array = name in _INDATA_ARRAY_BOUNDS or idx is not None
        if not is_array:
            if len(values) != 1:
                raise ValueError(f"too many values for scalar INDATA variable: {name}")
            if values[0] is not None:
                scalars[name] = [_parse_scalar(values[0])]
        else:
            entries = indexed.setdefault(name, {})
            positions = _fortran_positions(name, idx, len(values))
            for position, value in zip(positions, values, strict=True):
                if value is not None:
                    entries[position] = _parse_scalar(value)
    return scalars, indexed


# ---------------------------------------------------------------------------
# VmecInput
# ---------------------------------------------------------------------------


def _float_array(values, dtype=np.float64) -> np.ndarray:
    if values is None:
        return np.zeros((0,), dtype=dtype)
    return np.atleast_1d(np.asarray(values, dtype=dtype)).ravel()


def _dense_min_length(values, n: int) -> np.ndarray:
    """Dense float array zero-padded on the right to length >= ``n``."""
    arr = _float_array(values)
    if arr.size >= n:
        return arr
    return np.pad(arr, (0, n - arr.size))


def _fixed_length(values, n: int, fill: float = 0.0) -> np.ndarray:
    """Dense float array of exact length ``n`` (truncate or pad with ``fill``)."""
    arr = _float_array(values)
    out = np.full((n,), float(fill), dtype=np.float64)
    k = min(arr.size, n)
    out[:k] = arr[:k]
    return out


def _vmec_ns_prefix(values: Any) -> np.ndarray:
    """Return the positive nondecreasing prefix selected by ``readin.f``."""
    ns = np.atleast_1d(np.asarray(values, dtype=np.int64)).ravel()
    end = 0
    previous = 1
    for value in ns:
        if int(value) <= 0 or int(value) < previous:
            break
        previous = max(previous, int(value))
        end += 1
    return ns[:end].copy()


def _trim_aux(aux_s, aux_f) -> tuple[np.ndarray, np.ndarray]:
    """Trim spline knots to the strictly increasing leading segment.

    VMEC2000 fills unset ``*_AUX_S`` entries with -1 and locates the active
    knot count via ``minloc(aux_s(2:))`` (profile_functions.f); for the
    increasing knot vectors used in practice this is equivalent to cutting at
    the first non-increasing entry.  Both arrays are trimmed to the common
    valid length.
    """
    s = _float_array(aux_s)
    f = _float_array(aux_f)
    n = min(s.size, f.size)
    if n == 0:
        return np.zeros((0,)), np.zeros((0,))
    n_valid = n
    for idx in range(1, n):
        if s[idx] <= s[idx - 1]:
            n_valid = idx
            break
    return s[:n_valid].copy(), f[:n_valid].copy()


def _indata_values(
    name: str,
    scalars: Dict[str, List[Scalar]],
    indexed: Dict[str, Dict[Tuple[int, ...], Scalar]],
) -> list[Scalar]:
    """All explicitly assigned values for one INDATA variable."""
    return list(scalars.get(name, ())) + list(indexed.get(name, {}).values())


def _caller_level() -> int:
    """``stacklevel`` that points a warning, raised by the calling function, at the first frame outside vmex."""
    frame, level = sys._getframe(1), 1
    while frame.f_back is not None and frame.f_globals.get("__name__", "").startswith("vmex."):
        frame, level = frame.f_back, level + 1
    return level


def _unknown_names(unknown, known) -> str:
    """``unknown`` names, each with the closest known spelling when there is one."""
    import difflib

    return ", ".join(name + "".join(f" (did you mean {match}?)" for match in difflib.get_close_matches(name, known, 1))
                     for name in unknown)


def _validate_indata_modes(
    scalars: Dict[str, List[Scalar]],
    indexed: Dict[str, Dict[Tuple[int, ...], Scalar]],
) -> None:
    """Reject active VMEC2000 modes that VMEX cannot faithfully execute.

    This check deliberately runs before :class:`VmecInput` construction:
    parsing a switch is not evidence that the production force/iteration path
    honors it.  Neutral legacy spellings remain accepted so standard VMEC2000
    decks need not be edited merely to remove default-valued controls.
    """

    unknown = sorted((set(scalars) | set(indexed)) - _KNOWN_INDATA_NAMES)
    if unknown:
        raise ValueError("unknown INDATA variable(s): " + _unknown_names(unknown, _KNOWN_INDATA_NAMES))

    def first(name: str, default: Scalar) -> Scalar:
        values = scalars.get(name)
        return values[0] if values else default

    reconstruction_active = bool(first("LRECON", True)) and (
        int(first("ITSE", 0)) > 0 or int(first("IMSE", -1)) > 0
    )
    if reconstruction_active:
        raise UnsupportedInputModeError(
            "D00A_RECONSTRUCTION_MODE_UNSUPPORTED",
            "LRECON/ITSE/IMSE",
            "equilibrium reconstruction is not implemented",
        )
    if bool(first("LRFP", False)):
        raise UnsupportedInputModeError(
            "D00B_RFP_MODE_UNSUPPORTED",
            "LRFP",
            "reversed-field-pinch profile and vacuum semantics are not implemented",
        )

    trip3d_file = str(first("TRIP3D_FILE", "NONE")).strip().strip("'\"")
    if trip3d_file.upper() not in {"", "NONE"}:
        raise UnsupportedInputModeError(
            "D00E_TRIP3D_MODE_UNSUPPORTED",
            "TRIP3D_FILE",
            "TRIP3D external-field coupling is not implemented",
        )

    ah_active = any(float(value) != 0.0 for value in _indata_values("AH", scalars, indexed))
    at_active = False
    dense_at = scalars.get("AT", ())
    if dense_at:
        at_active = float(dense_at[0]) != 1.0 or any(
            float(value) != 0.0 for value in dense_at[1:]
        )
    for position, value in indexed.get("AT", {}).items():
        if len(position) == 1:
            expected = 1.0 if position[0] == 0 else 0.0
            at_active = at_active or float(value) != expected
    if ah_active or at_active:
        raise UnsupportedInputModeError(
            "D00F_ANIMEC_MODE_UNSUPPORTED",
            "AH/AT",
            "anisotropic-pressure/flow (ANIMEC) physics is not implemented",
        )

    precon_type = str(first("PRECON_TYPE", "NONE")).strip().upper()
    if precon_type not in {"", "NONE", "DEFAULT"} | _KRYLOV_PRECON_TYPES:
        raise UnsupportedInputModeError(
            "D00H_PRECONDITIONER_MODE_UNSUPPORTED",
            "PRECON_TYPE",
            "only NONE/DEFAULT (1-D) and the VMEC2000 Krylov solvers "
            "CG/GMRES/GMRESR/TFQMR are recognised",
        )
    if precon_type in _KRYLOV_PRECON_TYPES and int(first("PRE_NITER", -1)) != -1:
        raise UnsupportedInputModeError(
            "D00I_ITERATION_CONTROL_UNSUPPORTED",
            "PRE_NITER",
            "the VMEC2000 post-activation iteration-budget override is not implemented",
        )
    if int(first("MAX_MAIN_ITERATIONS", 1)) > 1:
        raise UnsupportedInputModeError(
            "D00I_ITERATION_CONTROL_UNSUPPORTED",
            "MAX_MAIN_ITERATIONS",
            "automatic continuation by additional NITER blocks is not implemented",
        )

    if bool(first("LBSUBS", False)):
        raise UnsupportedInputModeError(
            "D00J_OUTPUT_MODE_UNSUPPORTED",
            "LBSUBS",
            "the alternative VMEC2000 B_s WOUT diagnostic is not implemented",
        )
    if not bool(first("LNYQUIST", True)):
        raise UnsupportedInputModeError(
            "D00J_OUTPUT_MODE_UNSUPPORTED",
            "LNYQUIST",
            "suppressing Nyquist WOUT tables is not implemented",
        )
    if bool(first("LBOOZ", False)):
        raise UnsupportedInputModeError(
            "D00J_OUTPUT_MODE_UNSUPPORTED",
            "LBOOZ",
            "INDATA-driven Boozer output is not implemented; use the --booz CLI option",
        )
    # VMEC2000 / educational_VMEC auxiliary flags (VAC_1_2, LMAC, LEDGE_DUMP,
    # LOLDOUT, LWOUTTXT, LDIAGNO) do not alter equilibrium physics; accept them
    # silently so legacy decks run without RuntimeWarning noise.


# Keys of the JSON input format of the C++ VMEC reimplementation that VMEX
# accepts at their default only (its writer emits every key).  The -1 sentinels
# mean "use mpol/ntor".  INDATA equivalents: iteration_style=vmec_8_52 is the
# VMEC2000 iteration; lgiveup/fgiveup, lbsubs are INDATA LGIVEUP/FGIVEUP/LBSUBS
# (rejected at INDATA too); the rest have no INDATA control.
_JSON_DEFAULT_ONLY: Dict[str, Any] = {
    "vacuum_mpol": 0, "vacuum_ntor": 0, "signgs": -1,
    "iteration_style": "vmec_8_52", "lbsubs": False,
    "lambda_preconditioner_scale": 0.5, "always_fix_m1_gauge": False,
}
# Accepted at any value: VMEX always returns its final state and keeps no
# backup of the evaluated state, so neither changes a converged solve.
_JSON_ANY_VALUE = ("backup_evaluated_state", "return_outputs_even_if_not_converged")


def toml_as_json(path: Path, text: str) -> str:
    """``text`` as JSON when ``path`` is a ``.toml`` file, else unchanged."""
    if path.suffix.lower() != ".toml":
        return text
    if sys.version_info >= (3, 11):
        import tomllib
    else:  # pragma: no cover - Python 3.10
        import tomli as tomllib
    return json.dumps(tomllib.loads(text))


def _json_is_default(data: Dict[str, Any], key: str, default: Any) -> bool:
    value = data[key]
    if isinstance(default, str):
        return str(value).strip().lower() == default
    return value == default


def _validate_json_modes(data: Dict[str, Any]) -> None:
    """Apply the same no-silent-fallback policy to structured JSON controls."""
    method = str(data.get("free_boundary_method", "nestor")).strip().lower()
    if method != "nestor":
        raise UnsupportedInputModeError(
            "D00K_FREE_BOUNDARY_METHOD_UNSUPPORTED",
            "free_boundary_method",
            "VMEX JSON solves support NESTOR; only_coils/biest are different models",
        )

    for key in ("mpol", "ntor"):  # geometry resolution >= mpol/ntor or < 0: same
        geometry = data.get(key + "_geometry")
        if geometry is not None and 0 <= int(geometry) < int(data.get(key, 6 if key == "mpol" else 0)):
            raise UnsupportedInputModeError(
                "D00L_JSON_KEY_UNSUPPORTED", key + "_geometry",
                "a reduced R/Z resolution with full-resolution lambda is not "
                "implemented; VMEX uses one resolution for both",
            )
    for key, default in _JSON_DEFAULT_ONLY.items():
        if key in data and not _json_is_default(data, key, default):
            raise UnsupportedInputModeError(
                "D00L_JSON_KEY_UNSUPPORTED", key,
                f"only the default ({default!r}) is implemented; the "
                "VMEC2000 INDATA deck has no equivalent control",
            )

    field_names = {field.name for field in fields(VmecInput)}
    known = (field_names | {"adiabatic_index", "free_boundary_method"}
             | set(_JSON_DEFAULT_ONLY) | set(_JSON_ANY_VALUE)
             | {"mpol_geometry", "ntor_geometry", "lambda_precondition_checkerboard_terms"})
    if "dofs_curves" in data:
        raise ValueError("this is an ESSOS coils file, not a VMEC input; pass it as --coils with an LFREEB = T deck")
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(
            "unknown structured JSON input key(s): " + _unknown_names(unknown, known)
        )


@dataclass(frozen=True, eq=False)
class VmecInput:
    """Full ``&INDATA`` content with VMEC2000 semantics and defaults.

    Defaults are the initializations in ``read_indata_namelist``
    (``vmec_input.f``), after the ``readin.f`` normalizations documented in
    the module docstring.  Array fields are NumPy arrays; ``None`` defaults
    are resolved in ``__post_init__`` (they depend on ``mpol``/``ntor``).
    """

    # -- symmetry / resolution (readin.f) --
    lasym: bool = False          #: non-stellarator-symmetric mode
    nfp: int = 1                 #: number of field periods
    mpol: int = 6                #: poloidal modes m = 0..mpol-1
    ntor: int = 0                #: toroidal modes n = -ntor..ntor
    ntheta: int = 0              #: poloidal grid points (0 -> VMEC default)
    nzeta: int = 0               #: toroidal grid points (0 -> VMEC default)

    # -- multigrid ladder / stepping (runvmec.f, evolve.f) --
    ns_array: Any = None         #: radial surfaces per stage (default [31])
    ftol_array: Any = None       #: force tolerance per stage (default [1e-10])
    niter_array: Any = None      #: iteration cap per stage (default [100] = NITER)
    delt: float = 1.0            #: initial time step
    tcon0: float = 1.0           #: constraint-force multiplier (bcovar.f)
    lforbal: bool = False        #: replace m=1,n=0 R/Z forces by average force balance
    lmove_axis: bool = True      #: improve the axis when the first force sum is > 1e2
    lfull3d1out: bool = False    #: request the full threed1 output (J. Geiger)
    aphi: Any = None             #: radial-flux remap polynomial (default [1,0,...], len 20)
    phiedge: float = 1.0         #: total enclosed toroidal flux [Wb]
    nstep: int = 10              #: iterations between progress prints
    time_slice: float = 0.0      #: informational value in the VMEC run header

    # -- pressure profile (pmass; Pa before mu0 conversion) --
    pmass_type: str = "power_series"
    am: Any = None               #: pmass coefficients (dense, len >= 21)
    am_aux_s: Any = None         #: pmass spline knots s
    am_aux_f: Any = None         #: pmass spline values
    pres_scale: float = 1.0      #: pressure scale factor [Pa]
    gamma: float = 0.0           #: adiabatic index (JSON: also 'adiabatic_index')
    spres_ped: float = 1.0       #: pressure pedestal s (profil1d.f clamp)

    # -- current / iota profiles (pcurr / piota) --
    ncurr: int = 0               #: 0: prescribed iota, 1: prescribed current
    pcurr_type: str = "power_series"
    ac: Any = None               #: pcurr coefficients (dense, len >= 21)
    ac_aux_s: Any = None
    ac_aux_f: Any = None
    curtor: float = 0.0          #: total toroidal current [A]
    piota_type: str = "power_series"
    ai: Any = None               #: piota coefficients (dense, len >= 21)
    ai_aux_s: Any = None
    ai_aux_f: Any = None
    bloat: float = 1.0           #: profile-argument expansion factor

    # -- axis initial guess (n = 0..ntor) --
    raxis_c: Any = None          #: R axis cos coefficients (INDATA RAXIS_CC)
    zaxis_s: Any = None          #: Z axis sin coefficients (INDATA ZAXIS_CS)
    raxis_s: Any = None          #: R axis sin coefficients (lasym; RAXIS_CS)
    zaxis_c: Any = None          #: Z axis cos coefficients (lasym; ZAXIS_CC)

    # -- boundary coefficients, dense [n + ntor, m] of shape (2*ntor+1, mpol) --
    rbc: Any = None              #: R boundary cos(m u - n nfp v)
    zbs: Any = None              #: Z boundary sin(m u - n nfp v)
    rbs: Any = None              #: R boundary sin (lasym)
    zbc: Any = None              #: Z boundary cos (lasym)
    tvolume: float = -1.0        #: rescale the boundary to this volume [m^3] (<= 0: off)
    lvolume_rfix: bool = False   #: hold the m = 0 harmonics when rescaling

    # -- free boundary (readin.f) --
    lfreeb: bool = True          #: forced False when mgrid_file == 'NONE'
    mgrid_file: str = "NONE"
    extcur: Any = None           #: external coil-group currents [A]
    nvacskip: int = 1            #: vacuum-solve cadence (<= 0 -> nfp)

    # -- boundary spectral filtering / preconditioner --
    mfilter_fbdy: int = -1
    nfilter_fbdy: int = -1
    precon_type: str = "NONE"
    prec2d_threshold: float = 1e-30

    # -- VMEX extension: hot restart (no VMEC2000 equivalent) --
    restart_wout: str = ""       #: wout path to seed the solve from ('' = cold)

    # -- VMEX extension: free-boundary position control (no VMEC2000 equivalent) --
    lposition_control: bool = False  #: hold the plasma at a target radius with a vertical field
    position_target: float = 0.0     #: target axis radius [m]; <= 0 keeps the initial axis
    position_interval: int = 20      #: iterations between control updates
    position_gain: float = 4.0       #: proportional gain, in units of mu0 I / (4 pi R0^2)
    lgiveup: bool = False        #: stop the ladder after a stage above fgiveup*ftol
    fgiveup: float = 30.0        #: give-up factor on ftol (lgiveup)
    lambda_m0_floor: float | None = None  #: radial m=0 lambda preconditioner floor (None: diagonal)
    position_nmax: int = 0           #: highest helical harmonic controlled (0 = uniform B_Z only)
    lthree_terms: bool = False       #: free boundary from the three interface conditions instead of NESTOR
    #: directory of the file this input was read from (relative MGRID_FILE lookup); not compared or written
    source_dir: Any = dataclass_field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "lasym", bool(self.lasym))
        set_(self, "lforbal", bool(self.lforbal))
        set_(self, "lmove_axis", bool(self.lmove_axis))
        set_(self, "lfull3d1out", bool(self.lfull3d1out))
        for name in ("nfp", "mpol", "ntor", "ntheta", "nzeta", "ncurr", "nstep",
                     "nvacskip", "mfilter_fbdy", "nfilter_fbdy"):
            set_(self, name, int(getattr(self, name)))
        for name in ("delt", "tcon0", "phiedge", "time_slice", "pres_scale",
                     "gamma", "spres_ped", "curtor", "bloat",
                     "prec2d_threshold"):
            set_(self, name, float(getattr(self, name)))
        from .profiles import _PCURR_KINDS, _PIOTA_KINDS, _PMASS_KINDS

        for name, kinds in (("pmass_type", _PMASS_KINDS), ("pcurr_type", _PCURR_KINDS),
                            ("piota_type", _PIOTA_KINDS)):
            set_(self, name, str(getattr(self, name)).strip().lower())
            if getattr(self, name) not in kinds:
                raise ValueError(f"{name.upper()} = {getattr(self, name)!r} is not implemented; "
                                 f"supported: {', '.join(sorted(kinds))}")
        set_(self, "precon_type", str(self.precon_type).strip())
        set_(self, "mgrid_file", str(self.mgrid_file).strip())
        set_(self, "restart_wout", str(self.restart_wout).strip())
        set_(self, "tvolume", float(self.tvolume))
        set_(self, "lvolume_rfix", bool(self.lvolume_rfix))
        set_(self, "lposition_control", bool(self.lposition_control))
        set_(self, "position_target", float(self.position_target))
        set_(self, "position_interval", int(self.position_interval))
        set_(self, "position_gain", float(self.position_gain))
        set_(self, "position_nmax", int(self.position_nmax))
        if self.position_interval < 1:
            raise ValueError("POSITION_INTERVAL must be a positive iteration count")
        if self.position_gain <= 0.0:
            raise ValueError("POSITION_GAIN must be positive")
        if not 0 <= self.position_nmax <= max(int(self.ntor), 0):
            raise ValueError("POSITION_NMAX must lie between 0 and NTOR")
        set_(self, "lthree_terms", bool(self.lthree_terms))

        # readin.f stops at the first nonpositive or decreasing entry; later
        # values are outside multi_ns_grid and never reach runvmec.f.
        ns = _vmec_ns_prefix([31] if self.ns_array is None else self.ns_array)
        if ns.size == 0:
            ns = np.asarray([31], dtype=np.int64)
        n_stages = int(ns.size)
        set_(self, "ns_array", ns)
        ftol = _float_array([1e-10] if self.ftol_array is None else self.ftol_array)
        niter = np.atleast_1d(np.asarray(
            [100] if self.niter_array is None else self.niter_array, dtype=np.int64)).ravel()
        set_(self, "ftol_array", _fixed_length(ftol, n_stages, fill=float(ftol[-1]))
             if ftol.size else np.full((n_stages,), 1e-10))
        niter_full = np.full((n_stages,), int(niter[-1]) if niter.size else 100, dtype=np.int64)
        niter_full[: min(niter.size, n_stages)] = niter[: min(niter.size, n_stages)]
        set_(self, "niter_array", niter_full)

        # aphi: length 20, default [1, 0, ...] (vmec_input.f: aphi=0; aphi(1)=1).
        if self.aphi is None:
            aphi = np.zeros((20,)); aphi[0] = 1.0
        else:
            aphi = _fixed_length(self.aphi, 20)
        set_(self, "aphi", aphi)

        # Profile coefficient arrays: dense, at least the VMEC (0:20) extent.
        for name in ("am", "ac", "ai"):
            set_(self, name, _dense_min_length(getattr(self, name), 21))
        for pre in ("am", "ac", "ai"):
            s_arr, f_arr = _trim_aux(getattr(self, f"{pre}_aux_s"), getattr(self, f"{pre}_aux_f"))
            set_(self, f"{pre}_aux_s", s_arr)
            set_(self, f"{pre}_aux_f", f_arr)

        # Axis arrays: dense length ntor+1; read_indata_namelist zeroes the
        # n=0 sine coefficients (raxis_cs(0) = 0; zaxis_cs(0) = 0).
        for name in ("raxis_c", "zaxis_s", "raxis_s", "zaxis_c"):
            set_(self, name, _fixed_length(getattr(self, name), self.ntor + 1))
        self.raxis_s[0] = 0.0
        self.zaxis_s[0] = 0.0

        # Boundary coefficients: dense (2*ntor+1, mpol) indexed [n+ntor, m].
        shape = (2 * self.ntor + 1, self.mpol)
        for name in ("rbc", "zbs", "rbs", "zbc"):
            value = getattr(self, name)
            arr = np.zeros(shape) if value is None else np.asarray(value, dtype=np.float64)
            if arr.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
            set_(self, name, arr.copy())

        set_(self, "extcur", _float_array(self.extcur))
        # readin.f: IF (lfreeb .and. mgrid_file == 'NONE') lfreeb = .false.
        set_(self, "lfreeb", bool(self.lfreeb) and self.mgrid_file.upper() != "NONE")
        # readin.f: IF (nvacskip <= 0) nvacskip = nfp
        if self.nvacskip <= 0:
            set_(self, "nvacskip", self.nfp)

        # ``frozen=True`` protects attributes but not NumPy array contents.
        # Own and lock every array so an in-place edit cannot silently stale a
        # compiled solver/configuration cache; use ``dataclasses.replace`` with
        # an explicitly copied array to construct a modified input.
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, np.ndarray):
                value = np.array(value, copy=True); value.setflags(write=False)
                set_(self, field.name, value)

    # -- equality -----------------------------------------------------------

    def __eq__(self, other: object) -> bool:
        """Field-wise equality with exact array comparison."""
        if not isinstance(other, VmecInput):
            return NotImplemented
        for f in fields(self):
            if not f.compare:
                continue
            a, b = getattr(self, f.name), getattr(other, f.name)
            if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
                if not (np.shape(a) == np.shape(b) and np.array_equal(a, b)):
                    return False
            elif a != b:
                return False
        return True

    def change_resolution(
        self,
        *,
        mpol: int,
        ntor: int,
        ntheta: int | None = None,
        nzeta: int | None = None,
    ) -> "VmecInput":
        """Return a copy at the requested Fourier and real-space resolution.

        Fourier and axis coefficients present at both resolutions are copied;
        newly added modes are zero.  ``ntheta`` and ``nzeta`` keep their
        current values when omitted, including ``0`` for VMEC's automatic
        grid choice; a fixed grid can be too coarse for added modes, so pass
        ``ntheta=0, nzeta=0`` with them.  This method applies no optimization policy: callers
        choose every resolution explicitly.
        """
        mpol = int(mpol)
        ntor = int(ntor)
        ntheta = self.ntheta if ntheta is None else int(ntheta)
        nzeta = self.nzeta if nzeta is None else int(nzeta)
        if mpol < 1:
            raise ValueError("mpol must be at least 1")
        if ntor < 0:
            raise ValueError("ntor must be non-negative")
        if ntheta < 0:
            raise ValueError("ntheta must be non-negative")
        if nzeta < 0:
            raise ValueError("nzeta must be non-negative")

        ncopy = min(self.ntor, ntor)
        mcopy = min(self.mpol, mpol)
        axis = {}
        for name in ("raxis_c", "zaxis_s", "raxis_s", "zaxis_c"):
            values = np.zeros(ntor + 1)
            values[: ncopy + 1] = np.asarray(getattr(self, name))[: ncopy + 1]
            axis[name] = values

        old_rows = slice(self.ntor - ncopy, self.ntor + ncopy + 1)
        new_rows = slice(ntor - ncopy, ntor + ncopy + 1)
        boundary = {}
        for name in ("rbc", "zbs", "rbs", "zbc"):
            values = np.zeros((2 * ntor + 1, mpol))
            values[new_rows, :mcopy] = np.asarray(getattr(self, name))[
                old_rows, :mcopy
            ]
            boundary[name] = values

        return replace(
            self,
            mpol=mpol,
            ntor=ntor,
            ntheta=ntheta,
            nzeta=nzeta,
            **axis,
            **boundary,
        )

    # -- constructors ---------------------------------------------------------

    @classmethod
    def from_file(cls, path: str | Path) -> "VmecInput":
        """Read a VMEC input file, auto-detecting INDATA vs JSON format.

        Files whose first non-whitespace character is ``{`` (or with a
        ``.json`` suffix) are parsed as structured JSON; everything else as
        a classic ``&INDATA`` Fortran namelist (VMEC2000 ``readin.f``).  A
        ``.toml`` file holds the same keys as the JSON form.
        """
        path = Path(path)
        text = toml_as_json(path, path.read_text())
        if path.suffix.lower() == ".json" or text.lstrip()[:1] == "{":
            inp = cls.from_json_text(text)
        else:
            inp = cls.from_indata_text(text)
        object.__setattr__(inp, "source_dir", path.resolve().parent)
        return inp

    @classmethod
    def from_wout(cls, source) -> "VmecInput":
        """Make a runnable deck for the equilibrium stored in a WOUT.

        WOUT omits ``NCURR``, ``PRES_SCALE``, ``BLOAT`` and multigrid controls.
        The echoed profiles are checked against the solved profiles to infer
        the active constraint and pressure amplitude. ``APHI`` is recovered
        from ``phi``; a flux profile that no ``APHI`` polynomial reproduces
        is refused. Use ``restart_from``
        to seed a re-solve with the complete internal geometry.
        """
        from .wout import WoutData, read_wout
        from . import profiles

        w = source if isinstance(source, WoutData) else read_wout(source)
        ns, nfp, mpol, ntor = int(w.ns), int(w.nfp), int(w.mpol), int(w.ntor)
        if ns < 3 or nfp < 1 or mpol < 1 or ntor < 0:
            raise ValueError("WOUT has invalid resolution or field period count")
        if float(w.gamma) != 0.0:
            raise ValueError("WOUT cannot reconstruct a GAMMA != 0 input profile")
        if bool(w.lfreeb) and str(w.mgrid_file).strip().upper() in ("", "NONE"):
            raise ValueError("free-boundary WOUT has no MGRID_FILE to reconstruct")
        if not 0 <= int(w.nextcur) <= len(w.extcur):
            raise ValueError("WOUT has invalid external current count")
        mgrid_file = str(w.mgrid_file)
        if not isinstance(source, WoutData) and bool(w.lfreeb):
            beside_wout = Path(source).resolve().parent / mgrid_file
            if beside_wout.is_file():
                mgrid_file = str(beside_wout.resolve())

        modes_m = np.asarray(w.xm, dtype=float)
        modes_n = np.asarray(w.xn, dtype=float) / nfp
        if (len(modes_m) != len(modes_n)
                or np.any(modes_m != np.rint(modes_m))
                or np.any(modes_n != np.rint(modes_n))
                or np.any((modes_m < 0) | (modes_m >= mpol))
                or np.any(np.abs(modes_n) > ntor)
                or len(set(zip(modes_m, modes_n))) != len(modes_m)):
            raise ValueError("WOUT has invalid Fourier mode table")
        boundary = {name: np.zeros((2 * ntor + 1, mpol))
                    for name in ("rbc", "zbs", "rbs", "zbc")}
        for col, (mf, nf) in enumerate(zip(modes_m, modes_n)):
            m, n = int(mf), int(nf)
            for name, table in (("rbc", w.rmnc), ("zbs", w.zmns),
                                ("rbs", w.rmns), ("zbc", w.zmnc)):
                if table is not None:
                    boundary[name][n + ntor, m] = np.asarray(table)[-1, col]

        s_half = (np.arange(1, ns) - 0.5) / (ns - 1)
        phi = np.asarray(w.phi, dtype=float)
        phiedge = float(phi[-1])
        rate = np.diff(phi) * (ns - 1) / phiedge
        if np.max(np.abs(phi / phiedge - np.linspace(0, 1, ns))) <= 1e-6:
            rate = np.ones(ns - 1)  # APHI = 1, also when phi is stored in single precision
        for degree in range(min(ns - 2, 11)):  # one point more than coefficients, so a fit is a test
            fit = np.polynomial.Polynomial.fit(s_half, rate, degree, domain=[0, 1], window=[0, 1])
            if np.max(np.abs(fit(s_half) - rate)) <= 1e-9 * np.max(np.abs(rate)):
                break
        else:
            raise ValueError("no APHI polynomial of degree 11 or less fits the slope of the WOUT flux profile phi to "
                             f"1e-9 on {ns} surfaces (very few surfaces, or phi in single precision, also fail)")
        aphi = None
        if degree:  # the profiles are functions of the flux, not of the mesh position
            from .setup import _torflux_functions, validate_torflux_monotone

            aphi = fit.coef / np.arange(1, degree + 2)
            validate_torflux_monotone(aphi)
            torflux = _torflux_functions(aphi)[0]
            phiedge *= float(torflux(1.0))
            s_half = np.minimum(np.asarray(torflux(s_half)) / aphi.sum(), 1.0)
            aphi /= aphi.sum()

        def solved_knots(half, full):
            from scipy.interpolate import CubicSpline

            x = np.r_[0.0, s_half, 1.0]
            y = np.r_[full[0], half, full[-1]]
            chosen = np.unique(np.rint(np.linspace(0, ns, min(ns + 1, 11)))
                               .astype(int)).tolist()
            for _ in range(min(ns + 1, 101) - len(chosen)):
                error = np.abs(y - CubicSpline(x[chosen], y[chosen],
                                               bc_type="natural")(x))
                error[chosen] = 0.0
                index = int(np.argmax(error))
                if error[index] <= 1e-12 * max(1.0, np.max(np.abs(y))):
                    break
                chosen.append(index)
                chosen.sort()
            return x[chosen], y[chosen]

        # The pressure presets are an input echo.  Recover their missing
        # amplitude only if they reproduce the output half-mesh pressure.
        observed = np.asarray(w.pres, dtype=float)[1:]
        try:
            raw = np.asarray(profiles.pressure(
                w.pmass_type or "power_series", w.am, w.am_aux_s, w.am_aux_f,
                s_half), dtype=float)
        except NotImplementedError:
            pressure_kind_supported = False
            raw = np.zeros_like(observed)
        else:
            pressure_kind_supported = True
        denom = float(np.dot(raw, raw))
        scale = float(np.dot(raw, observed) / denom) if denom > 0 else 1.0
        pressure = dict(pmass_type=w.pmass_type or "power_series", am=w.am,
                        am_aux_s=w.am_aux_s, am_aux_f=w.am_aux_f,
                        pres_scale=scale)
        if (not pressure_kind_supported or not np.isfinite(scale) or scale < 0
                or np.max(np.abs(scale * raw - observed)) >
                1e-5 * max(1.0, np.max(np.abs(observed)))):
            knots, values = solved_knots(observed, np.asarray(w.presf, dtype=float))
            pressure = dict(pmass_type="cubic_spline",
                            am_aux_s=knots, am_aux_f=values,
                            pres_scale=1.0)

        try:
            echoed_iota = np.asarray(profiles.iota(
                w.piota_type or "power_series", w.ai, w.ai_aux_s, w.ai_aux_f,
                s_half), dtype=float)
        except NotImplementedError:
            echoed_iota = np.full(ns - 1, np.nan)
        output_iota = np.asarray(w.iotas, dtype=float)[1:]
        current_constrained = (bool(w.lrfp) or not w.piota_type
                               or not np.all(np.isfinite(echoed_iota))
                               or np.max(np.abs(echoed_iota - output_iota)) >
                               1e-5 * max(1.0, np.max(np.abs(output_iota))))
        iota = dict(piota_type=w.piota_type or "power_series", ai=w.ai,
                    ai_aux_s=w.ai_aux_s, ai_aux_f=w.ai_aux_f)
        if current_constrained and (bool(w.lrfp) or not w.piota_type
                                    or w.pcurr_type not in profiles._PCURR_KINDS
                                    or not np.any(np.asarray(w.ac))
                                    and abs(float(w.ctor)) > 1e-6):
            # An external WOUT may have no usable current-profile echo.
            # Preserve its solved iota as the reproducible constraint.
            knots, values = solved_knots(output_iota, np.asarray(w.iotaf, dtype=float))
            iota = dict(piota_type="cubic_spline", ai_aux_s=knots,
                        ai_aux_f=values)
            current_constrained = False

        return cls(
            lasym=bool(w.lasym), nfp=nfp, mpol=mpol, ntor=ntor,
            ns_array=[ns], ftol_array=[float(w.ftolv) if w.ftolv > 0 else 1e-10],
            niter_array=[max(1000, int(w.niter))],
            phiedge=phiedge, aphi=aphi, gamma=0.0,
            ncurr=int(current_constrained), curtor=float(w.ctor),
            pcurr_type=(w.pcurr_type if w.pcurr_type in profiles._PCURR_KINDS
                        else "power_series"), ac=w.ac,
            ac_aux_s=w.ac_aux_s, ac_aux_f=w.ac_aux_f,
            lfreeb=bool(w.lfreeb), mgrid_file=mgrid_file,
            lmove_axis=bool(w.lmove_axis),
            extcur=np.asarray(w.extcur)[:int(w.nextcur)],
            raxis_c=w.raxis_cc, zaxis_s=w.zaxis_cs,
            raxis_s=w.raxis_cs, zaxis_c=w.zaxis_cc,
            **boundary, **pressure, **iota,
        )

    @classmethod
    def from_indata_text(cls, text: str) -> "VmecInput":
        """Build from ``&INDATA`` namelist text (VMEC2000 read_indata_namelist)."""
        scalars, indexed = _read_indata_text(text)
        _validate_indata_modes(scalars, indexed)
        booz = re.search(r"^[ \t]*&\s*BOOZ_XFORM_JAX\b(.*?)^[ \t]*/", text, re.I | re.M | re.S)
        if booz and re.search(r"\bLBOOZ\s*=\s*\.?T", re.sub(r"!.*", "", booz.group(1)), re.I):
            from .errors import notice_once

            notice_once(
                "booz-namelist",
                "LBOOZ = T in &BOOZ_XFORM_JAX is not read: the solve writes no Boozer file; run "
                "vmex --booz (with --mbooz, --nbooz, --booz-surfaces) on the input or its wout",
            )

        def get(name: str, default=None):
            values = scalars.get(name)
            if not values:
                return default
            return values[0] if len(values) == 1 else values

        def get_list(name: str) -> list | None:
            values = scalars.get(name)
            if values is None:
                return None
            return list(values)

        def vector(
            name: str,
            *,
            lower: int,
            default: list[float] | np.ndarray | None = None,
            size: int | None = None,
        ) -> np.ndarray:
            """Apply dense and indexed namelist assignments to one vector.

            Fortran namelist reads overlay assignments onto the
            ``read_indata_namelist`` defaults: ``APHI(2)=...`` must retain
            the default ``APHI(1)=1``, and indexed profile/multigrid entries
            must be honored, not ignored.
            """
            dense = get_list(name) or []
            entries = indexed.get(name, {})
            indexed_length = max(
                (idx[0] - lower + 1 for idx in entries if len(idx) == 1),
                default=0,
            )
            default_values = _float_array(default)
            length = size if size is not None else max(
                len(dense), indexed_length, int(default_values.size)
            )
            out = _fixed_length(default_values, length) if length else np.zeros((0,))
            if dense:
                count = min(len(dense), length)
                out[:count] = np.asarray(dense[:count], dtype=float)
            for idx, value in entries.items():
                if len(idx) != 1:
                    continue
                position = idx[0] - lower
                if 0 <= position < length:
                    out[position] = float(value)
            return out

        mpol = int(get("MPOL", 6))
        ntor = int(get("NTOR", 0))

        # vmec_input.f initializes NS_ARRAY(1)=31.  readin.f's explicitly
        # requested old-style sentinel NS_ARRAY(1)=0 expands to NSIN then 31.
        ns_array = vector("NS_ARRAY", lower=1, default=[31])
        if ns_array.size and int(ns_array[0]) == 0:
            ns_array = np.asarray([max(3, int(get("NSIN", 31))), 31], dtype=np.int64)
        ns_array = _vmec_ns_prefix(ns_array)
        if ns_array.size == 0:
            ns_array = np.asarray([31], dtype=np.int64)
        n_stages = int(ns_array.size)

        # ftol_array: FTOL_ARRAY, or scalar FTOL (vmec_input.f: ftol_array(1)=ftol).
        ftol_default = np.zeros((n_stages,))
        ftol_default[0] = float(get("FTOL", 1e-10))
        ftol_array = vector(
            "FTOL_ARRAY", lower=1, default=ftol_default
        )
        if ftol_array.size and float(ftol_array[0]) == 0.0:
            target_ftol = float(get("FTOL", 1e-10))
            if n_stages == 1:
                ftol_array[0] = target_ftol
            else:
                stage = np.arange(n_stages, dtype=float)
                ftol_array[:n_stages] = 1.0e-8 * (
                    1.0e8 * target_ftol
                ) ** (stage / float(n_stages - 1))
        # vmec_input.f initializes every NITER_ARRAY entry to -1, and replaces
        # the complete array with NITER only when no element was assigned.
        niter_assigned = "NITER_ARRAY" in scalars or "NITER_ARRAY" in indexed
        niter_default = np.full((n_stages,), -1 if niter_assigned else int(get("NITER", 100)))
        niter_array = vector(
            "NITER_ARRAY", lower=1, default=niter_default
        )

        def axis(name: str, legacy: str | None = None) -> np.ndarray:
            out = _fixed_length(get_list(name) or [], ntor + 1)
            for idx, value in indexed.get(name, {}).items():
                if len(idx) == 1 and 0 <= idx[0] <= ntor:
                    out[idx[0]] = float(value)
            if legacy is not None:
                # Backwards compatibility (read_indata_namelist):
                # WHERE (raxis /= 0) raxis_cc = raxis (idem zaxis -> zaxis_cs).
                old = _fixed_length(get_list(legacy) or [], ntor + 1)
                for idx, value in indexed.get(legacy, {}).items():
                    if len(idx) == 1 and 0 <= idx[0] <= ntor:
                        old[idx[0]] = float(value)
                out = np.where(old != 0.0, old, out)
            return out

        def boundary(name: str) -> np.ndarray:
            grid = np.zeros((2 * ntor + 1, mpol))
            for idx, value in indexed.get(name, {}).items():
                if len(idx) != 2:
                    continue
                n, m = idx
                if -ntor <= n <= ntor and 0 <= m < mpol:
                    grid[n + ntor, m] = float(value)
            return grid

        extcur = vector("EXTCUR", lower=1)

        aphi_default = np.zeros((20,))
        aphi_default[0] = 1.0

        return cls(
            lasym=bool(get("LASYM", False)),
            nfp=int(get("NFP", 1)),
            mpol=mpol,
            ntor=ntor,
            ntheta=int(get("NTHETA", 0)),
            nzeta=int(get("NZETA", 0)),
            ns_array=ns_array,
            ftol_array=ftol_array,
            niter_array=niter_array,
            delt=float(get("DELT", 1.0)),
            tcon0=float(get("TCON0", 1.0)),
            lforbal=bool(get("LFORBAL", False)),
            lmove_axis=bool(get("LMOVE_AXIS", True)),
            lfull3d1out=bool(get("LFULL3D1OUT", False)),
            aphi=vector("APHI", lower=1, default=aphi_default, size=20),
            phiedge=float(get("PHIEDGE", 1.0)),
            nstep=int(get("NSTEP", 10)),
            time_slice=float(get("TIME_SLICE", 0.0)),
            pmass_type=str(get("PMASS_TYPE", "power_series")),
            am=vector("AM", lower=0, default=np.zeros((21,)), size=21),
            am_aux_s=vector("AM_AUX_S", lower=1),
            am_aux_f=vector("AM_AUX_F", lower=1),
            pres_scale=float(get("PRES_SCALE", 1.0)),
            gamma=float(get("GAMMA", 0.0)),
            spres_ped=float(get("SPRES_PED", 1.0)),
            ncurr=int(get("NCURR", 0)),
            pcurr_type=str(get("PCURR_TYPE", "power_series")),
            ac=vector("AC", lower=0, default=np.zeros((21,)), size=21),
            ac_aux_s=vector("AC_AUX_S", lower=1),
            ac_aux_f=vector("AC_AUX_F", lower=1),
            curtor=float(get("CURTOR", 0.0)),
            piota_type=str(get("PIOTA_TYPE", "power_series")),
            ai=vector("AI", lower=0, default=np.zeros((21,)), size=21),
            ai_aux_s=vector("AI_AUX_S", lower=1),
            ai_aux_f=vector("AI_AUX_F", lower=1),
            bloat=float(get("BLOAT", 1.0)),
            raxis_c=axis("RAXIS_CC", legacy="RAXIS"),
            zaxis_s=axis("ZAXIS_CS", legacy="ZAXIS"),
            raxis_s=axis("RAXIS_CS"),
            zaxis_c=axis("ZAXIS_CC"),
            rbc=boundary("RBC"),
            zbs=boundary("ZBS"),
            rbs=boundary("RBS"),
            zbc=boundary("ZBC"),
            lfreeb=bool(get("LFREEB", True)),
            mgrid_file=str(get("MGRID_FILE", "NONE")),
            extcur=extcur,
            nvacskip=int(get("NVACSKIP", 1)),
            mfilter_fbdy=int(get("MFILTER_FBDY", -1)),
            nfilter_fbdy=int(get("NFILTER_FBDY", -1)),
            precon_type=str(get("PRECON_TYPE", "NONE")),
            prec2d_threshold=float(get("PREC2D_THRESHOLD", 1e-30)),
            restart_wout=str(get("RESTART_WOUT", "")),
            tvolume=float(get("TVOLUME", -1.0)),
            lvolume_rfix=bool(get("LVOLUME_RFIX", False)),
            lposition_control=bool(get("LPOSITION_CONTROL", False)),
            position_target=float(get("POSITION_TARGET", 0.0)),
            position_interval=int(get("POSITION_INTERVAL", 20)),
            position_gain=float(get("POSITION_GAIN", 4.0)),
            position_nmax=int(get("POSITION_NMAX", 0)),
            lthree_terms=bool(get("LTHREE_TERMS", False)),
            lgiveup=bool(get("LGIVEUP", False)),
            fgiveup=float(get("FGIVEUP", 30.0)),
        )

    @classmethod
    def from_json_text(cls, text: str) -> "VmecInput":
        """Build from structured JSON text (layout of the C++ VMEC reimplementation).

        Same key names as the dataclass fields; ``adiabatic_index`` is
        accepted as an alias for ``gamma``; ``rbc/zbs/rbs/zbc`` are sparse
        ``{"m", "n", "value"}`` lists; axis arrays are dense.  The VMEC++
        ``free_boundary_method="nestor"`` spelling is accepted.  Other
        free-boundary methods and unknown keys fail explicitly instead of
        being silently ignored.
        """
        data = json.loads(text)
        # Reserved execution-metadata section: run controls, never physics.
        # ``vmex.core.run_options`` validates and consumes it; the physics
        # schema stays compatible once it is removed.
        data.pop("_vmex", None)
        _validate_json_modes(data)
        floor = data.get("lambda_precondition_checkerboard_terms")
        if floor is not None and "lambda_m0_floor" not in data:
            data["lambda_m0_floor"] = float(floor) if float(floor) >= 0 else None
        if "adiabatic_index" in data and "gamma" not in data:
            data["gamma"] = data["adiabatic_index"]

        mpol = int(data.get("mpol", 6))
        ntor = int(data.get("ntor", 0))

        def boundary(name: str) -> np.ndarray | None:
            entries = data.get(name)
            if entries is None:
                return None
            grid = np.zeros((2 * ntor + 1, mpol))
            for entry in entries:
                n, m = int(entry["n"]), int(entry["m"])
                if -ntor <= n <= ntor and 0 <= m < mpol:
                    grid[n + ntor, m] = float(entry["value"])
            return grid

        kwargs: Dict[str, Any] = {}
        field_names = {f.name for f in fields(cls)}
        for name in field_names - {"rbc", "zbs", "rbs", "zbc"}:
            if name in data and data[name] is not None:
                kwargs[name] = data[name]
        for name in ("rbc", "zbs", "rbs", "zbc"):
            grid = boundary(name)
            if grid is not None:
                kwargs[name] = grid
        kwargs["mpol"] = mpol
        kwargs["ntor"] = ntor
        if "lfreeb" not in kwargs:
            kwargs["lfreeb"] = False  # default of that format
        return cls(**kwargs)

    # -- writers --------------------------------------------------------------

    def to_json(self, path: str | Path) -> Path:
        """Write JSON in that format that round-trips through :meth:`from_file`.

        Boundary coefficients are written as sparse ``{"m","n","value"}``
        lists (nonzero entries only); axis and profile arrays are dense.
        """
        def sparse(grid: np.ndarray) -> list:
            entries = []
            for n_shift, m in zip(*np.nonzero(grid)):
                entries.append({"m": int(m), "n": int(n_shift) - self.ntor,
                                "value": float(grid[n_shift, m])})
            return entries

        data: Dict[str, Any] = {}
        for f in fields(self):
            if not f.compare:
                continue
            value = getattr(self, f.name)
            if f.name in ("rbc", "zbs", "rbs", "zbc"):
                data[f.name] = sparse(value)
            elif isinstance(value, np.ndarray):
                data[f.name] = value.tolist()
            else:
                data[f.name] = value
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1) + "\n")
        return path

    def to_indata(self, path: str | Path) -> Path:
        """Write a classic ``&INDATA`` namelist that round-trips exactly.

        Floats are written with 17 significant digits so re-parsing
        reproduces the same binary values; empty arrays are omitted.
        """
        def fmt(value) -> str:
            if isinstance(value, (bool, np.bool_)):
                return ".TRUE." if value else ".FALSE."
            if isinstance(value, (int, np.integer)):
                return str(int(value))
            if isinstance(value, (float, np.floating)):
                return f"{float(value):.17E}"
            return "'" + str(value).replace("'", "''") + "'"

        lines: List[str] = ["&INDATA"]

        def put(name: str, value) -> None:
            if isinstance(value, np.ndarray):
                if value.size == 0:
                    return
                lines.append(f"  {name} = " + ", ".join(fmt(v) for v in value.tolist()))
            else:
                lines.append(f"  {name} = {fmt(value)}")

        put("LASYM", self.lasym)
        put("NFP", self.nfp)
        put("MPOL", self.mpol)
        put("NTOR", self.ntor)
        put("NTHETA", self.ntheta)
        put("NZETA", self.nzeta)
        put("NS_ARRAY", self.ns_array)
        put("FTOL_ARRAY", self.ftol_array)
        put("NITER_ARRAY", self.niter_array)
        put("DELT", self.delt)
        put("TCON0", self.tcon0)
        put("LFORBAL", self.lforbal)
        put("LMOVE_AXIS", self.lmove_axis)
        put("LFULL3D1OUT", self.lfull3d1out)
        put("APHI", self.aphi)
        put("PHIEDGE", self.phiedge)
        put("NSTEP", self.nstep)
        put("TIME_SLICE", self.time_slice)
        put("GAMMA", self.gamma)
        put("SPRES_PED", self.spres_ped)
        put("PRES_SCALE", self.pres_scale)
        put("PMASS_TYPE", self.pmass_type)
        put("AM", self.am)
        put("AM_AUX_S", self.am_aux_s)
        put("AM_AUX_F", self.am_aux_f)
        put("NCURR", self.ncurr)
        put("CURTOR", self.curtor)
        put("PCURR_TYPE", self.pcurr_type)
        put("AC", self.ac)
        put("AC_AUX_S", self.ac_aux_s)
        put("AC_AUX_F", self.ac_aux_f)
        put("PIOTA_TYPE", self.piota_type)
        put("AI", self.ai)
        put("AI_AUX_S", self.ai_aux_s)
        put("AI_AUX_F", self.ai_aux_f)
        put("BLOAT", self.bloat)
        put("LFREEB", self.lfreeb)
        put("MGRID_FILE", self.mgrid_file)
        put("EXTCUR", self.extcur)
        put("NVACSKIP", self.nvacskip)
        put("MFILTER_FBDY", self.mfilter_fbdy)
        put("NFILTER_FBDY", self.nfilter_fbdy)
        put("PRECON_TYPE", self.precon_type)
        put("PREC2D_THRESHOLD", self.prec2d_threshold)
        if self.restart_wout:
            put("RESTART_WOUT", self.restart_wout)
        if self.tvolume > 0.0:
            put("TVOLUME", self.tvolume)
            put("LVOLUME_RFIX", self.lvolume_rfix)
        if self.lposition_control:
            put("LPOSITION_CONTROL", True)
            put("POSITION_TARGET", self.position_target)
            put("POSITION_INTERVAL", self.position_interval)
            put("POSITION_GAIN", self.position_gain)
            put("POSITION_NMAX", self.position_nmax)
        if self.lthree_terms:
            put("LTHREE_TERMS", True)
        put("RAXIS_CC", self.raxis_c)
        put("ZAXIS_CS", self.zaxis_s)
        if self.lasym or np.any(self.raxis_s) or np.any(self.zaxis_c):
            put("RAXIS_CS", self.raxis_s)
            put("ZAXIS_CC", self.zaxis_c)
        for name, grid in (("RBC", self.rbc), ("ZBS", self.zbs),
                           ("RBS", self.rbs), ("ZBC", self.zbc)):
            for n_shift, m in zip(*np.nonzero(grid)):
                lines.append(
                    f"  {name}({int(n_shift) - self.ntor},{int(m)}) = "
                    f"{fmt(float(grid[n_shift, m]))}"
                )
        lines.append("/")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
        return path
