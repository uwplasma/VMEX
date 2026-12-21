"""``vmex`` command-line entry point (new core, fixed-boundary).

VMEC2000 counterpart: the ``xvmec2000`` executable driver
(``Sources/TimeStep/vmec.f`` / ``runvmec.f``): parse the input deck, run the
``NS_ARRAY`` multigrid ladder with VMEC2000-format console output, write the
``wout_<case>.nc`` file, and print the ``fileout.f`` termination summary.

The solve path is the clean-room core end to end:
:class:`vmex.core.input.VmecInput` (INDATA or structured JSON) ->
:func:`vmex.core.multigrid.solve_multigrid` (fixed boundary) or
:func:`vmex.core.multigrid.solve_free_boundary_multigrid` (free boundary) ->
:func:`vmex.core.wout.wout_from_state` -> :func:`vmex.core.wout.write_wout`,
plus the core plotting (``--plot``), Boozer (``--booz``), alpha-particle
tracing (``--trace``, ESSOS) and coil optimization (``--coils``, ESSOS) drivers.

Zero-crash policy: every failure maps to a typed
:class:`vmex.core.errors.VmecError`; the CLI prints the VMEC2000
``werror`` message plus a one-line hint and exits with the matching
``ier_flag`` code.

Free-boundary routing (``LFREEB = T``):

- a readable mgrid file goes to the full free-boundary ``NS_ARRAY`` ladder
  with the VMEC2000
  console output (``In VACUUM`` block, ``VACUUM PRESSURE TURNED ON`` banner)
  and free-boundary wout metadata (``nextcur``/``extcur``/``curlabel``/
  ``mgrid_mode``);
- a missing mgrid file is an input error (exit code 5), so a free-boundary
  deck never runs as a fixed-boundary one (VMEC2000 warns and does);
- ``MGRID_FILE = 'DIRECT_COILS'`` (or the ``--coils PATH`` flag) builds the external
  field from an ESSOS coils file (``essos.coils.Coils``): the Biot-Savart field
  is tabulated directly into an in-memory
  :class:`vmex.core.mgrid.MgridField` via ``MgridField.from_coils``
  (``solve_free_boundary(inp, external_field=mgrid_field)``); requires ESSOS.

Both symmetric and LASYM NESTOR potential and surface-field arrays are
exported to wout.

Iteration-budget exhaustion (``ier_flag = 2``): the CLI keeps the final
state, writes the WOUT, and prints the full equilibrium summary +
``MORE ITERATIONS REQUIRED`` termination block, the VMEC2000 ``fileout.f``
behavior, where a mere NITER exhaustion of the final grid still terminates
normally through the output path.  The exit code remains the distinct
``ier_flag = 2``.  Fatal numerical/Jacobian errors never produce a WOUT
and exit with their own ``ier_flag`` codes.

``LFULL3D1OUT`` does not gate that WOUT.  ``vmec.f`` re-enters ``runvmec``
with ``ictrl(1) = output_flag + cleanup_flag`` on ``more_iter_flag``, and
sets ``ictrl(2) = 0`` (``norm_term_flag``); ``LFULL3D1OUT=T`` only upgrades
that to ``successful_term_flag`` for the extra threed1 request message.
``runvmec.f`` calls ``fileout`` whenever ``ier_flag /= more_iter_flag``, and
``fileout.f`` computes ``lwrite = lterm .or. ier_flag == more_iter_flag``
before ``wrout``, so the WOUT is written either way.  VMEX keeps the
non-convergence visible where VMEC2000 loses it: ``wout.ier_flag`` records
``2`` rather than the ``0`` ``vmec.f`` substitutes.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import time
from importlib import resources
from pathlib import Path

# Suppress noisy C++ logging from XLA/PjRt before any JAX import.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")

from .errors import (
    INPUT_ERROR_FLAG,
    WERROR_MESSAGES,
    VmecError,
    VmecInputError,
)

_TEST_INPUT_NAME = "input.nfp4_QH_warm_start"
_TEST_FTOL = 1.0e-12
_PLOT_AUTO = "__vmex_plot_auto__"
_OPTIMIZE_COILS = "__vmex_optimize_coils__"


def _package_version() -> str:
    from .._compat import declared

    return declared()[0]


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def case_from_input(path: Path) -> str:
    """Case name from an input path (``input.solovev`` -> ``solovev``)."""
    name = path.name
    if name.startswith("input."):
        case = name.split("input.", 1)[-1]
    elif name.startswith("input_"):
        case = name.split("input_", 1)[-1]
    else:
        case = path.stem
    for suffix in (".json", ".toml"):
        case = case[: -len(suffix)] if case.endswith(suffix) else case
    return case or path.stem


def resolve_wout_path(*, input_path: Path, outdir: Path | None) -> Path:
    """Default ``wout_<case>.nc`` path for an input file."""
    base_dir = Path(outdir) if outdir is not None else input_path.parent
    return base_dir / f"wout_{case_from_input(input_path)}.nc"


def _is_wout_path(path: Path) -> bool:
    lower = path.name.lower()
    return path.suffix.lower() == ".nc" and not lower.startswith(("boozmn_", "mout_"))


def _is_mout_path(path: Path) -> bool:
    return path.name.lower().startswith("mout_") and path.suffix.lower() == ".nc"


def _is_boozmn_path(path: Path) -> bool:
    return path.name.lower().startswith("boozmn_") and path.suffix.lower() == ".nc"


def _restart_source(args, inp, input_path: Path) -> Path | None:
    """Hot-restart wout path: ``--restart`` wins over the deck's RESTART_WOUT.

    The CLI flag resolves like any command-line path (relative to the working
    directory); the deck key resolves relative to the input file, matching
    how VMEC2000 treats MGRID_FILE-style deck references.
    """
    if getattr(args, "restart", None):
        return Path(args.restart)
    deck_value = str(getattr(inp, "restart_wout", "") or "").strip()
    if not deck_value:
        return None
    deck_path = Path(deck_value)
    return deck_path if deck_path.is_absolute() else input_path.parent / deck_path


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def _positive(kind, *, zero: bool = False):
    """argparse type: a ``kind`` (int or float) greater than zero, or at least zero with ``zero``."""
    def parse(text: str):
        value = kind(text)
        if not (value >= 0 if zero else value > 0):
            raise argparse.ArgumentTypeError(f"must be {'at least' if zero else 'greater than'} zero, got {text}")
        return value

    return parse


class _Parser(argparse.ArgumentParser):
    """Command-line mistakes exit 5 like every other input error; 2 stays "more iterations required"."""

    def error(self, message: str):
        self.print_usage(sys.stderr)
        self.exit(INPUT_ERROR_FLAG, f"{self.prog}: error: {message}\n")


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the ``vmex`` executable (``vmec`` alias)."""
    p = _Parser(
        prog="vmex",
        description=(
            "vmex equilibrium solver (fixed- and free-boundary core).\n\n"
            "  vmex input.X           — solve (INDATA or structured JSON), write wout_X.nc\n"
            "  vmex --plot wout_*.nc  — diagnostic plots from a WOUT file\n"
            "  vmex --plot mout_*.nc  — straight-axis mirror diagnostics\n"
            "  vmex --booz wout_*.nc  — run booz_xform_jax, write boozmn_*.nc\n"
            "  vmex --plot boozmn_*.nc— Boozer contour/spectrum plots\n"
            "  vmex --trace wout_*.nc — trace alpha particles (ESSOS), plot losses\n"
            "  vmex --turbulence input.X — solve, then GKX linear + nonlinear turbulence\n"
            "  vmex --neoclassical wout_*.nc — DKX neoclassical transport, plot panels\n"
            "  vmex --alfven wout_*.nc — ALFVEX Alfven continuum gaps and a gap mode\n"
            "  vmex --stability wout_*.nc — AGNI finite-n ideal-MHD stability per mode family\n"
            "  vmex --scale input.X [B R] — scale an input or WOUT\n"
            "  vmex --to-input wout_*.nc — reconstruct input.* from a WOUT\n"
            "  vmex --doctor          — installation and JAX backend diagnostics\n"
            "  vmex --test            — run and plot the bundled quick-start case\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.set_defaults(optimize_coils=False)
    p.add_argument(
        "input",
        type=str,
        nargs="?",
        default=None,
        help=(
            "VMEC input file (input.* namelist or VMEC++ .json), DESC text/HDF5/pickle file to solve, or a "
            "wout_*.nc/mout_*.nc/boozmn_*.nc file for --plot/--booz."
        ),
    )
    p.add_argument(
        "scale_factors",
        type=float,
        nargs="*",
        metavar="SCALE",
        help="with --scale: optional multiplicative B_scale R_scale factors",
    )
    p.add_argument("--desc-tol", type=float, default=0.01,
                   help="DESC boundary truncation bound (0..0.01; 0 retains all nonzero modes).")
    p.add_argument(
        "--scale",
        action="store_true",
        help=(
            "Write a dimensionally scaled input or WOUT (*_scaled). Two "
            "positional factors mean B_scale R_scale; omitting them targets "
            "ARIES-CS size, <B>=5.8646 T and a=1.7044 m (see --scale-target)."
        ),
    )
    p.add_argument("--to-input", action="store_true",
                   help="Write input.<case> from a WOUT without solving it.")
    p.add_argument(
        "--scale-target", choices=("volavgB", "axis"), default="volavgB",
        help=(
            "ARIES-CS convention for --scale and --trace: 'volavgB' (default) "
            "VMEC volavgB=5.8646 T, Aminor_p=1.7044 m (the ARIES-CS wout; "
            "Landreman-Buller-Drevlak 2022, Paul 2022); 'axis' Boozer B00 on "
            "the axis 5.7 T, a=1.7 m (Landreman & Paul 2022)."
        ),
    )
    p.add_argument(
        "--plot",
        metavar="PATH",
        type=str,
        nargs="?",
        const=_PLOT_AUTO,
        default=None,
        help=(
            "Generate plots. With a wout_*.nc file, plot WOUT diagnostics; with a "
            "mout_*.nc file, plot straight-axis mirror diagnostics; with a "
            "boozmn_*.nc file, plot Boozer diagnostics; with an input file, solve "
            "first and plot the resulting WOUT. If PATH is omitted, the positional "
            "input path is used."
        ),
    )
    p.add_argument(
        "--booz",
        action="store_true",
        help=(
            "Run booz_xform_jax after solving an input file, or directly from a "
            "wout_*.nc file, and write boozmn_*.nc."
        ),
    )
    p.add_argument("--mbooz", type=_positive(int), default=32, help="Boozer poloidal resolution (default: 32).")
    p.add_argument("--nbooz", type=_positive(int), default=32, help="Boozer toroidal resolution (default: 32).")
    p.add_argument(
        "--booz-surfaces",
        type=str,
        default=None,
        help="Boozer surfaces: comma/space-separated normalized s values, or 'all' (default).",
    )
    p.add_argument(
        "--trace",
        action="store_true",
        help=(
            "Trace charged particles (fusion alphas by default; Boozer guiding centre, ESSOS), "
            "scaled in memory to ARIES-CS size: print the loss fraction, write "
            "*_trace.json/.npz, *_trace.png and *_trace_3d.png. Works on a "
            "wout_*.nc input or after solving an input file. The defaults "
            "(500 alphas, 1e-2 s) take about a minute on 10 CPU cores; cost "
            "scales as particles x tmax / timestep."
        ),
    )
    p.add_argument(
        "--trace-tmax", type=_positive(float), default=1e-2,
        help="Tracing horizon in seconds (default: 1e-2; cost is linear in it).",
    )
    p.add_argument(
        "--trace-particles", type=_positive(int), default=500,
        help="Number of particles (default: 500; cost is linear, sigma ~ 1/sqrt(N)).",
    )
    p.add_argument("--trace-energy-eV", type=float, default=None, help="Kinetic energy [eV]; default fusion-alpha energy.")
    p.add_argument("--trace-mass-kg", type=float, default=None, help="Particle mass [kg]; default alpha mass.")
    p.add_argument("--trace-charge-coulomb", type=float, default=None, help="Signed nonzero charge [C]; default alpha charge.")
    p.add_argument(
        "--trace-no-scale", action="store_true",
        help="Trace the equilibrium as given instead of at ARIES-CS size.",
    )
    p.add_argument(
        "--trace-s", type=float, default=0.25,
        help="Launch surface s = psi/psi_b for surface births (default: 0.25).",
    )
    p.add_argument(
        "--trace-birth", choices=("surface", "volume"), default="surface",
        help="Birth on --trace-s (default) or through the volume at the D-T fusion rate.",
    )
    p.add_argument(
        "--trace-seed", type=int, default=42,
        help="Sampling seed for births and collisions (default: 42).",
    )
    p.add_argument(
        "--trace-method", choices=("adaptive8", "adaptive", "rk4", "dopri5", "dopri8"), default="adaptive8",
        help="Orbit integrator (default: adaptive8, error-controlled Dopri8; adaptive is Dopri5; "
             "rk4, dopri5 and dopri8 take fixed steps of --trace-timestep).",
    )
    p.add_argument(
        "--trace-tolerance", type=_positive(float), default=None,
        help="Embedded-error tolerance of the adaptive integrators (default: 3e-7).",
    )
    p.add_argument(
        "--trace-compact", action=argparse.BooleanOptionalAction, default=None,
        help="Compact early losses when supported (default: on; --no-trace-compact disables it).",
    )
    p.add_argument(
        "--trace-timestep", type=_positive(float), default=None,
        help=(
            "Fixed-step methods: the orbit step in seconds (default: 1.25e-7 times "
            "Aminor_p/1.7044 m). Adaptive methods: only the first trial step."
        ),
    )
    p.add_argument(
        "--trace-times", type=_positive(int), default=1000,
        help="Samples of the loss-fraction curve (default: 1000).",
    )
    p.add_argument(
        "--trace-no-resolution-check", action="store_true",
        help="Do not warn when the equilibrium spectrum is truncated (edge modes above 3e-3 of m = 1).",
    )
    p.add_argument(
        "--trace-mode-cut", type=float, default=None,
        help="Drop Boozer |B| modes below this fraction of the largest amplitude (default: 2e-4; "
             "1e-3 misses losses in precise quasisymmetry).",
    )
    p.add_argument("--trace-angle-grid", type=int, default=None,
                   help="ESSOS angular table points per wavelength (default: 6); 0 uses the direct spectrum.")
    p.add_argument(
        "--collisional", action="store_true",
        help=(
            "With --trace: Monte Carlo collisions (pitch-angle scattering, slowing "
            "down, energy diffusion) on electrons, D and T with n = n0 (1 - s^5), "
            "T = T0 (1 - s)."
        ),
    )
    p.add_argument(
        "--trace-ne0", type=_positive(float), default=4e20,
        help="On-axis electron density [m^-3] for --collisional and volume births (default: 4e20).",
    )
    p.add_argument(
        "--trace-te0", type=_positive(float), default=12.0,
        help="On-axis temperature [keV] for --collisional and volume births (default: 12).",
    )
    p.add_argument(
        "--turbulence", action="store_true",
        help=(
            "Gyrokinetic turbulence with GKX (pip install 'vmex[turbulence]') on one flux "
            "tube of the solved equilibrium or a wout_*.nc: linear ky scan (gamma, omega, "
            "eigenfunction) plus a nonlinear ITG run to saturation (heat/particle flux, spectra, "
            "phi(x,y)). Defaults: s=0.5, alpha=0, a/LTi=3, a/Ln=1, adiabatic electrons, 96x96 grid, "
            "three poloidal turns, float32. The nonlinear run sets the cost: up to t=800 it took about 25 minutes on one "
            "A100 GPU (one Landreman-Paul QA run at the defaults); on 32 CPU cores its first chunk (t=15) took over "
            "6 minutes; --turbulence-tmax caps it. Writes *_turbulence.out.nc (GKX), "
            "*_turbulence*.png, *_turbulence.json and the GKX decks; everything else is TurbulenceSettings in Python."
        ),
    )
    p.add_argument("--turbulence-s", type=float, default=0.5,
                   help="Flux-tube surface, normalized toroidal flux (default: 0.5).")
    p.add_argument("--turbulence-alpha", type=float, default=0.0, help="Field-line label alpha (default: 0).")
    p.add_argument("--turbulence-gradients", type=float, nargs=2, default=(3.0, 1.0), metavar=("TPRIM", "FPRIM"),
                   help="a/L_T and a/L_n of every species (default: 3 1).")
    p.add_argument("--turbulence-kinetic-electrons", action="store_true",
                   help="Kinetic electrons (m_e/m_i = 1/3670) on a coarse 16x16 grid instead of adiabatic ones; slower.")
    p.add_argument("--turbulence-tmax", type=_positive(float), default=None,
                   help="Cap on the nonlinear run in a/v_ti; GKX stops earlier once the heat flux saturates (default: 800).")
    p.add_argument("--outdir", type=str, default=None, help="Directory for wout/boozmn/figure output (default: alongside the input).")
    p.add_argument("--quiet", action="store_true", help="Silence the VMEC-style stdout.")
    p.add_argument(
        "--mode",
        type=str,
        default="cli",
        choices=("cli", "jit"),
        help=(
            "Fixed-boundary solver lane: 'cli' (jitted blocks with host residual "
            "checks, live printing, exact-ftol exit) or 'jit' (single "
            "lax.while_loop). Free-boundary and mirror decks always run the 'cli' lane."
        ),
    )
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "none", "cpu", "gpu", "cuda", "rocm", "tpu"),
        help=(
            "JAX solve placement: automatic VMEX policy (default), 'none' to "
            "follow JAX, or an explicit platform."
        ),
    )
    p.add_argument(
        "--polish",
        metavar="MODE",
        type=str,
        nargs="?",
        const="true",
        default=None,
        choices=("auto", "true", "false"),
        help=(
            "Force-balance polishing after the finest stage (axisymmetric "
            "fixed-boundary decks with NCURR=0, GAMMA=0): 'auto' (polish when "
            "supported), 'true' (the bare flag), or 'false'. Overrides the "
            "!@VMEX POLISH input directive; the default follows the file."
        ),
    )
    p.add_argument(
        "--no-polish",
        dest="polish",
        action="store_const",
        const="false",
        help="Disable polishing regardless of the input directive.",
    )
    p.add_argument(
        "--polish-fail",
        type=str,
        default=None,
        choices=("error", "fallback", "warn"),
        help=(
            "What a failed polish does: raise (error), return the unpolished "
            "state (fallback), or return it with a warning (warn)."
        ),
    )
    p.add_argument("--ftol", type=_positive(float, zero=True), default=None, help="Override the final-stage FTOL_ARRAY tolerance.")
    p.add_argument("--max-iter", type=_positive(int), default=None, help="Override the final-stage NITER_ARRAY iteration cap.")
    p.add_argument(
        "--restart",
        metavar="WOUT",
        type=str,
        default=None,
        help=(
            "Hot-restart the solve from a wout_*.nc file (VMEX- or "
            "VMEC2000-written): the equilibrium state is rebuilt from the "
            "file, coarse multigrid rungs at or below its resolution are "
            "skipped, and radial/mode-table differences are resampled. "
            "Overrides a RESTART_WOUT deck entry."
        ),
    )
    p.add_argument(
        "--prefetch-compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Overlap compilation of the next multigrid rung (default: on; "
            "--no-prefetch-compile lowers peak memory)."
        ),
    )
    p.add_argument(
        "--jacobian-retries",
        type=int,
        default=2,
        help=(
            "Best-checkpoint retries after 75 Jacobian resets (default: 2; "
            "0 preserves the VMEC2000 fatal-stop policy)."
        ),
    )
    p.add_argument(
        "--coils",
        metavar="PATH",
        type=str,
        nargs="?",
        const=_OPTIMIZE_COILS,
        default=None,
        help=(
            "Without a path: optimize coils for the equilibrium (ESSOS; wout_*.nc, or an "
            "input file after solving it), scaled with the boundary's major radius R: print the "
            "|B.n|/|B| and distance checks and write *_coils.json, *_coils_summary.json, "
            "*_coils.png, *_coils_3d.png, *_coils_boundary.vts and *_coils.vtu. "
            "With --scale the equilibrium is scaled to ARIES-CS size "
            "first. With a path: an ESSOS coils file (.json or .npz with dofs_curves, dofs_currents, "
            "n_segments, nfp, stellsym) supplying the external field of an "
            "LFREEB = T deck: tabulated via ESSOS into an in-memory mgrid "
            "instead of a standalone mgrid file (pairs with MGRID_FILE = "
            "'DIRECT_COILS'; requires ESSOS)."
        ),
    )
    p.add_argument("--coils-count", type=int, default=None,
                   help="With --coils: coils per half field period (default: 4).")
    p.add_argument("--coils-order", type=int, default=None,
                   help="With --coils: Fourier order of each coil coordinate (default: 5).")
    p.add_argument("--coils-initial-radius", type=float, default=None, metavar="RADIUS",
                   help="With --coils: starting circle radius [m] (default: R / 2, enlarged to clear the boundary).")
    p.add_argument("--coils-max-evaluations", type=int, default=None, metavar="N",
                   help="With --coils: L-BFGS-B evaluations of the objective and its gradient (default: 500, "
                        "about 450 iterations; cost is linear in it).")
    p.add_argument("--coils-max-length", type=float, default=None, metavar="L",
                   help="With --coils: coil length [m] above which it is penalized (default: 3 pi R / 2).")
    p.add_argument("--coils-max-curvature", type=float, default=None, metavar="K",
                   help="With --coils: curvature [1/m] above which it is penalized (default: 5 / R).")
    p.add_argument("--coils-min-distance", type=float, default=None, metavar="D",
                   help="With --coils: coil-coil distance [m] below which it is penalized (default: R / 10).")
    p.add_argument("--coils-min-surface-distance", type=float, default=None, metavar="D",
                   help="With --coils: coil-boundary distance [m] below which it is penalized (default: 0.3 R).")
    p.add_argument(
        "--neoclassical",
        action="store_true",
        help=(
            "Neoclassical transport with DKX after solving an input file, or "
            "from a wout_*.nc file: monoenergetic D11/D31/D33, ambipolar Er, "
            "bootstrap <j.B> against the equilibrium's, species fluxes and |B|; "
            "writes *_neoclassical.png and *_neoclassical.h5 (requires dkx)."
        ),
    )
    p.add_argument(
        "--nc-preset", choices=("quick", "default", "full"), default="default",
        help="--neoclassical resolution: quick (smoke, not reportable), default, full.",
    )
    p.add_argument(
        "--nc-profiles", metavar="JSON", default=None,
        help=(
            "--neoclassical kinetic profiles: JSON with ne_coeffs [m^-3], Te_coeffs, "
            "Ti_coeffs [eV] (polynomials in s, lowest order first) and optional "
            "helicity_n (0 QA, +/-1 QH). Also draws the Redl <j.B>. Default: DKX "
            "splits the WOUT pressure with T_i = T_e."
        ),
    )
    p.add_argument(
        "--nc-er", type=float, default=None, metavar="KV_PER_M",
        help="--neoclassical radial electric field [kV/m] (default: the ambipolar root).",
    )
    p.add_argument(
        "--alfven", action="store_true",
        help=(
            "Shear-Alfven continuum with ALFVEX (pip install 'vmex[alfven]') after solving an input "
            "file, or from a wout_*.nc: local gaps per mode family (TAE, EAE, MAE, HAE, BAE) and a gap "
            "mode clear of the continuum. Writes *_alfven.png and *_alfven.json. Frequencies scale as the density^(-1/2)."
        ),
    )
    p.add_argument("--alfven-config", metavar="TOML", default=None,
                   help="--alfven harmonics, grid and plasma from an `alfvex run` case file (unknown keys are rejected).")
    p.add_argument("--alfven-density", type=_positive(float), default=None, metavar="M3",
                   help="--alfven ion number density [m^-3] (default: 1e19).")
    p.add_argument("--alfven-ion-mass", type=_positive(float), default=None, metavar="AMU",
                   help="--alfven ion mass [amu] (default: 2).")
    p.add_argument(
        "--stability", action="store_true",
        help=(
            "Global ideal-MHD stability with AGNI (pip install 'vmex[stability]', Python 3.12+) after "
            "solving an input file, or from a wout_*.nc: the most unstable mode of each toroidal mode "
            "family (fixed boundary), a table of gamma^2 and *_finite_n.png with xi^rho at three planes."
        ),
    )
    p.add_argument("--stability-families", type=int, nargs="+", default=None, metavar="Q",
                   help="--stability families: q in 0..NFP-1 (n = q + NFP k), or toroidal mode numbers n "
                        "for an axisymmetric equilibrium (default: every family; n = 1 2 3).")
    p.add_argument("--stability-resolution", type=int, nargs=3, default=None, metavar=("NRHO", "MPOL", "NTOR"),
                   help="--stability radial shells and displacement bandwidth "
                        "(default: 10 5 4 for stellarators, 32 12 0 for tokamaks).")
    p.add_argument("--stability-ballooning", choices=("off", "profile", "scan"), default="profile",
                   help="--stability infinite-n ballooning check, run before AGNI: lambda per surface and the "
                        "most unstable eigenfunction in *_ballooning.png (profile, default), plus lambda against "
                        "field line and ballooning angle on that surface (scan), or off.")
    p.add_argument("--stability-no-reconverge", action="store_true",
                   help="--stability on a wout_*.nc: use it as written instead of re-converging it at its ns first.")
    p.add_argument(
        "--doctor",
        action="store_true",
        help="Print installation, Python, package, and JAX backend diagnostics.",
    )
    p.add_argument(
        "--test",
        action="store_true",
        help=(
            "Run the bundled input.nfp4_QH_warm_start quick-start case: solve, "
            "write the wout file, and plot it."
        ),
    )
    p.add_argument("--version", action="version", version=f"vmex {_package_version()}")
    return p


def _parse_booz_surfaces(text: str | None):
    """Parse ``--booz-surfaces``: ``None``/'all' -> all, else float list."""
    if text is None:
        return None
    cleaned = text.strip().lower()
    if cleaned in ("", "all"):
        return None
    tokens = [tok for tok in re.split(r"[,\s]+", text.strip()) if tok]
    try:
        return [float(tok) for tok in tokens]
    except ValueError as exc:
        raise VmecInputError(
            WERROR_MESSAGES[INPUT_ERROR_FLAG],
            hint=f"--booz-surfaces expects 'all' or numbers, got {text!r}",
        ) from exc


# ---------------------------------------------------------------------------
# VMEC2000-format console output around the solve
# ---------------------------------------------------------------------------


def _preamble(case: str, *, time_slice: float = 0.0) -> str:
    """Run header block (vmec.f banner, structural match to xvmec2000)."""
    import platform

    now = time.localtime()
    date = time.strftime("%b %d,%Y", now)
    clock = time.strftime("%H:%M:%S", now)
    return (
        " - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -\n"
        f"  SEQ =    1 TIME SLICE {float(time_slice):11.4E}\n"
        f"  PROCESSING INPUT.{case}\n"
        f"  THIS IS VMEX, VERSION {_package_version()}\n"
        "  Lambda: Full Radial Mesh. L-Force: hybrid full/half.\n"
        "\n"
        f"  COMPUTER: {platform.node()}   OS: {platform.system()}   "
        f"RELEASE: {platform.release()}   DATE = {date}  TIME = {clock}\n"
    )


def _threed1_summary(wout) -> str:
    """Compact threed1-style equilibrium summary from the WoutData.

    The iota/|B| lines report wout quantities directly: the ``iotaf``
    full-mesh endpoints, ``b0`` (eqfor.f: ``rbtor0 / R_axis(v=0)``, the
    toroidal field at the v=0 axis point), and the ``(m=0, n=0)`` mode of
    ``bmnc`` on the outermost HALF-mesh surface (the angular average of
    |B| there, the closest edge-|B| scalar the wout carries).

    Quantities that can be legitimately tiny, iota (near-axisymmetric
    decks have |iota| ~ 1e-10), beta, and the MHD energy, print in
    E-notation; fixed-point %f would render them as ``-0.000000``.  The
    |B|, radius, and volume lines are O(1)-positive and stay fixed-point.
    """
    import numpy as np

    iotaf = np.asarray(wout.iotaf, dtype=float).ravel()
    bmnc = np.asarray(wout.bmnc, dtype=float)
    lines = [
        "",
        f" Aspect Ratio          = {float(wout.aspect):14.6f}",
        f" Plasma Volume         = {float(wout.volume_p):14.6f} [M**3]",
        f" Major Radius          = {float(wout.Rmajor_p):14.6f} [M]",
        f" Minor Radius          = {float(wout.Aminor_p):14.6f} [M]",
        f" Volume Average B      = {float(wout.volavgB):14.6f} [T]",
        f" Iota on Axis          = {float(iotaf[0]):14.6E}",
        f" Iota at Edge          = {float(iotaf[-1]):14.6E}",
        f" |B| on Axis (b0)      = {float(wout.b0):14.6f} [T]",
        f" <|B|> at Edge (half)  = {float(bmnc[-1, 0]):14.6f} [T]",
        f" beta total            = {float(wout.betatotal):14.6E}",
        f" MHD Energy (wb + wp)  = {float(wout.wb) + float(wout.wp):14.6E}",
        "",
    ]
    return "\n".join(lines)


def _timing_block(read_s: float, solve_s: float, wout_s: float) -> str:
    """IO/solver timing breakdown (fileout.f layout)."""
    return (
        f"    TIME TO INPUT/OUTPUT           {read_s + wout_s:12.2f}\n"
        f"       READ IN DATA                {read_s:12.2f}\n"
        f"       WRITE OUT DATA TO WOUT      {wout_s:12.2f}\n"
        f"    TIME IN SOLVER                 {solve_s:12.2f}\n"
    )


# ---------------------------------------------------------------------------
# Solve + wout
# ---------------------------------------------------------------------------


def _read_input(input_path: Path):
    """Parse the deck into a :class:`VmecInput` (typed error on failure)."""
    return _read_request(input_path).input


def _read_request(input_path: Path):
    """Parse the deck plus its VMEX execution directives."""
    from .run_options import read_input_request

    try:
        return read_input_request(input_path)
    except VmecError:
        raise
    except Exception as exc:
        raise VmecInputError(
            WERROR_MESSAGES[INPUT_ERROR_FLAG],
            hint=f"{input_path.name}: {exc}",
        ) from exc


def _resolve_polish_cli(args, file_options):
    """CLI flags > file directive > default, with the source recorded."""
    from .run_options import resolve_run_options

    polish = None
    if args.polish is not None:
        polish = {"auto": "auto", "true": True, "false": False}[args.polish]
    options, sources = resolve_run_options(
        file_options,
        polish=polish,
        polish_fail=args.polish_fail,
    )
    cli_supplied = {"polish": args.polish, "polish_fail": args.polish_fail}
    sources = {name: ("cli" if cli_supplied[name] is not None else origin)
               for name, origin in sources.items()}
    return options, sources


#: MGRID_FILE sentinel selecting the direct-coil Biot-Savart external field.
_DIRECT_COILS = "DIRECT_COILS"


class _FreeBoundaryPlan:
    """Resolved free-boundary routing: solver kwargs + wout metadata."""

    def __init__(self, *, solver_kwargs, nextcur=0, extcur=None,
                 mgrid_mode="", curlabel=None, banner=""):
        self.solver_kwargs = dict(solver_kwargs)
        self.banner = banner
        self.nextcur = int(nextcur)
        self.extcur = extcur
        self.mgrid_mode = str(mgrid_mode)
        self.curlabel = curlabel


def _coils_mgrid_field(path: Path, *, nr: int = 96, nphi: int = 32,
                       nz: int = 96):  # pragma: no cover  (ESSOS-only; unavailable in CI)
    """:class:`~vmex.core.mgrid.MgridField` from an ESSOS coils file.

    vmex keeps no coil code, coils live in ESSOS (:class:`essos.coils.Coils`).
    Accepts the ``Coils.to_json`` layout (``.json``) or the same keys in an
    ``.npz`` archive (``dofs_curves`` of shape ``(n_base_coils, 3,
    2*order + 1)``, ``dofs_currents``, ``n_segments``, ``nfp``, ``stellsym``,
    optional ``currents_scale``).  File loading is all this adds over the
    library seam :meth:`~vmex.core.mgrid.MgridField.from_coils`, which spans
    the coil bounding box and tabulates the Biot-Savart field into an
    in-memory :class:`~vmex.core.mgrid.MgridField`, the same field type the
    mgrid-file lane produces, with no temporary file.
    """
    import numpy as np

    from .._compat import require_optional

    require_optional("essos", "--coils")
    from essos.coils import Coils, Curves

    from .mgrid import MgridField

    try:
        if path.suffix.lower() == ".npz":
            with np.load(path) as npz:
                data = {key: npz[key] for key in npz.files}
            dofs = np.asarray(data["dofs_curves"], dtype=float)
            currents = np.asarray(data["dofs_currents"], dtype=float).reshape(-1)
            n_segments = int(np.asarray(data["n_segments"]).reshape(-1)[0])
            nfp = int(np.asarray(data.get("nfp", 1)).reshape(-1)[0])
            stellsym = bool(np.asarray(data.get("stellsym", False)).reshape(-1)[0])
            scale = float(np.asarray(data.get("currents_scale", 1.0)).reshape(-1)[0])
            coils = Coils(Curves(dofs, n_segments, nfp, stellsym), currents * scale)
        else:
            coils = Coils.from_json(str(path))
    except (KeyError, ValueError, OSError, TypeError) as exc:
        raise VmecInputError(
            WERROR_MESSAGES[INPUT_ERROR_FLAG],
            hint=(
                f"--coils {path.name}: expected an ESSOS coils file (.json/.npz "
                "with dofs_curves, dofs_currents, n_segments, nfp, stellsym): "
                f"{exc}"
            ),
        ) from exc

    return MgridField.from_coils(coils, ir=int(nr), jz=int(nz), kp=int(nphi))


def _free_boundary_plan(args, inp, input_path: Path, *, emit):
    """Free-boundary routing policy (``None`` -> fixed-boundary solve, for LFREEB = F).

    - readable mgrid -> :class:`_FreeBoundaryPlan` with ``mgrid_path`` and
      the wout coil metadata (``nextcur``/``extcur``/``curlabel``/
      ``mgrid_mode``) read from the file;
    - missing mgrid -> :class:`VmecInputError`;
    - ``--coils`` / ``MGRID_FILE = 'DIRECT_COILS'`` -> plan with
      ``external_field`` from :func:`_coils_mgrid_field` (``nextcur = 0``: the
      coil currents live in the coils file, not in EXTCUR).
    """
    coils_arg = getattr(args, "coils", None)
    if not bool(inp.lfreeb):
        if coils_arg:
            raise VmecInputError(
                WERROR_MESSAGES[INPUT_ERROR_FLAG],
                hint="--coils requires an LFREEB = T input deck",
            )
        return None

    mgrid_name = str(inp.mgrid_file or "").strip().strip("'\"")
    if coils_arg or mgrid_name.upper() == _DIRECT_COILS:  # pragma: no cover  (ESSOS-only)
        if not coils_arg:
            raise VmecInputError(
                WERROR_MESSAGES[INPUT_ERROR_FLAG],
                hint=(
                    "MGRID_FILE = 'DIRECT_COILS' needs --coils <essos_coils"
                    ".json|.npz>, or use the Python API: solve_free_boundary("
                    "inp, external_field=MgridField.from_cartesian_field(...)) "
                    "with a field built from ESSOS coils (essos.fields.BiotSavart)"
                ),
            )
        coils_path = Path(coils_arg).expanduser().resolve()
        if not coils_path.exists():
            raise VmecInputError(
                WERROR_MESSAGES[INPUT_ERROR_FLAG],
                hint=f"coils file not found: {coils_path}",
            )
        return _FreeBoundaryPlan(
            solver_kwargs={"external_field": _coils_mgrid_field(coils_path)},
        )

    mgrid = Path(mgrid_name).expanduser()
    if not mgrid.is_absolute():
        mgrid = (input_path.parent / mgrid).resolve()
    if not mgrid.exists():
        raise VmecInputError(
            WERROR_MESSAGES[INPUT_ERROR_FLAG],
            hint=(f"mgrid file not found: {mgrid}; set MGRID_FILE to an existing mgrid file, "
                  "or set MGRID_FILE = 'DIRECT_COILS' and pass --coils with an ESSOS coils file"),
        )

    from .mgrid import deck_extcur, read_mgrid

    data = read_mgrid(mgrid)
    extcur = deck_extcur(inp.extcur, data)
    return _FreeBoundaryPlan(
        solver_kwargs={"mgrid_path": mgrid},
        nextcur=int(data.nextcur), extcur=extcur,
        mgrid_mode=str(data.mgrid_mode), curlabel=tuple(data.coil_groups),
        banner=_mgrid_banner(mgrid, data, extcur),
    )


def _mgrid_banner(path: Path, data, extcur) -> str:
    """Startup summary of the vacuum table and the currents applied to it."""
    import numpy as np

    fmt = lambda v: ", ".join(f"{x:.6g}" for x in np.ravel(v))  # noqa: E731
    raw = np.asarray(data.raw_coil_cur, dtype=float)
    groups = ", ".join(str(g).strip() for g in data.coil_groups) or "unnamed"
    text = (f"  Opening vacuum field file: {path.name}\n"
            f"  mgrid: NFP = {data.nfp}, mode {data.mgrid_mode}, {data.nextcur} coil groups ({groups}),"
            f" R in [{data.rmin:.6g}, {data.rmax:.6g}] m, Z in [{data.zmin:.6g}, {data.zmax:.6g}] m,"
            f" {data.ir} x {data.jz} x {data.kp} (R x Z x phi)\n"
            f"  B = sum EXTCUR * table (VMEC2000, every mode), EXTCUR = {fmt(extcur)};"
            f" file currents raw_coil_cur = {fmt(raw)} A\n")
    if (str(data.mgrid_mode).upper()[:1] in "RN" and np.any(np.abs(raw) != 1.0)
            and np.allclose(extcur, raw)):
        text += ("  WARNING: EXTCUR equals raw_coil_cur on a mode-R table, which already carries those"
                 " currents; the coil field is applied twice. MAKEGRID raw tables expect EXTCUR near 1.\n")
    return text


def _stage_overrides(inp, *, ftol: float | None, max_iter: int | None):
    """Final-stage ftol/niter overrides for the multigrid ladder."""
    import numpy as np

    ftol_array = niter_array = None
    n_stages = int(np.atleast_1d(np.asarray(inp.ns_array)).size)
    if ftol is not None:
        ftol_array = np.resize(np.asarray(inp.ftol_array, dtype=float), n_stages)
        ftol_array[-1] = float(ftol)
    if max_iter is not None:
        niter_array = np.resize(np.asarray(inp.niter_array, dtype=np.int64), n_stages)
        niter_array[-1] = int(max_iter)
    return ftol_array, niter_array


def _write_wout_from_result(inp, input_path: Path, result, wout_path: Path,
                            freeb_plan=None):
    """Build the full VMEC2000-compatible wout dataset and write it.

    ``freeb_plan`` (a :class:`_FreeBoundaryPlan`) supplies the free-boundary
    coil metadata (``nextcur``/``extcur``/``mgrid_mode``/``curlabel``).
    """
    import numpy as np

    from .wout import wout_from_state, write_wout

    if getattr(result, "three_terms", None) is not None:  # the fitted boundary's fixed-boundary equilibrium
        inp, freeb_plan = result.three_terms.input, None

    # fsqt history (wrout.f nstore_seq subsampling of fsqr + fsqz).
    history = np.asarray(result.fsq_history, dtype=float)
    fsqt = None
    if history.size:
        total = history[:, 0] + history[:, 1]
        stride = total.size // 100 + 1
        fsqt = total[stride - 1 :: stride][:100]

    freeb_kwargs = {}
    if freeb_plan is not None:
        freeb_kwargs = dict(
            nextcur=freeb_plan.nextcur, extcur=freeb_plan.extcur,
            mgrid_mode=freeb_plan.mgrid_mode, curlabel=freeb_plan.curlabel,
        )
    lconm1 = getattr(result, "lconm1", True)
    state = (
        result.polished_state
        if result.polished_state is not None
        else result.state
    )
    if (
        result.native_equilibrium is not None
        and result.polish_report is not None
        and bool(result.polish_report.converged)
    ):
        # A certified polish lives between the solve-mesh nodes; sampled at
        # the solve resolution the stable wout reconstruction cannot recover
        # it (see polished_wout_state).  Export the native state on the
        # denser certifiable mesh instead.  Unpolished results (and failed
        # polishes) take the unchanged path above.
        from .polish import polished_wout_input, polished_wout_state

        state = polished_wout_state(
            result.native_equilibrium, inp,
            solve_ns=int(np.shape(np.asarray(result.state.R_cos))[0]),
        )
        inp = polished_wout_input(result.native_equilibrium, inp)
        lconm1 = True  # polished_wout_state resamples in the default constrained basis.
    wout = wout_from_state(
        inp=inp,
        state=state, lconm1=lconm1,
        fsqr=float(result.fsqr), fsqz=float(result.fsqz), fsql=float(result.fsql),
        fsqt=fsqt,
        niter=int(result.iterations),
        converged=bool(result.converged),
        input_extension=case_from_input(input_path),
        vacuum_output=result.vacuum,
        **freeb_kwargs,
    )
    write_wout(wout_path, wout)
    return wout


def _solve_input_file(args, input_path: Path, outdir: Path | None, *, emit) -> int:
    """Full solve pipeline for one input deck (fixed- or free-boundary)."""
    case = case_from_input(input_path)
    verbose = not bool(args.quiet)

    t0 = time.perf_counter()
    request = _read_request(input_path)
    inp = request.input
    polish_options, polish_sources = _resolve_polish_cli(args, request.options)
    read_s = time.perf_counter() - t0

    if verbose:
        # end="": the preamble already ends with a newline, and the stage
        # banner opens with one — the default print newline would stack a
        # second consecutive blank line after the COMPUTER line.
        emit(_preamble(case, time_slice=float(getattr(inp, "time_slice", 0.0))), end="")
    restart_source = _restart_source(args, inp, input_path)
    if restart_source is not None and verbose:
        emit(f" RESTART : seeding from {restart_source}")

    freeb_plan = _free_boundary_plan(args, inp, input_path, emit=emit)
    if verbose and freeb_plan is not None and freeb_plan.banner:
        emit(freeb_plan.banner, end="")
    # VMEC2000 turns off LFREEB when the requested mgrid cannot be opened.
    # Use that effective mode in setup and WOUT metadata, not merely in CLI
    # routing; otherwise a fixed-boundary fallback is mislabeled free-boundary.
    effective_inp = inp
    if bool(getattr(inp, "lfreeb", False)) and freeb_plan is None:
        import dataclasses

        effective_inp = dataclasses.replace(inp, lfreeb=False)

    if verbose and polish_options.polish is not False:
        emit(f" POLISH  : {polish_options.polish!r} "
             f"(from {polish_sources['polish']})")

    t1 = time.perf_counter()
    if freeb_plan is not None:
        if polish_options.polish is not False:
            raise VmecInputError(
                "force-balance polishing requires a fixed-boundary input",
                hint=("the polish request came from the "
                      f"{polish_sources['polish']}; drop it or pass "
                      "--no-polish"),
            )
        from .multigrid import solve_free_boundary_multigrid

        ftol_array, niter_array = _stage_overrides(
            inp, ftol=args.ftol, max_iter=args.max_iter)
        result = solve_free_boundary_multigrid(
            inp, ftol_array=ftol_array, niter_array=niter_array,
            restart_from=restart_source,
            verbose=verbose,
            emit=emit,
            # vmec.f sends an NITER-exhausted state through fileout whether
            # or not LFULL3D1OUT is set; see the module docstring.
            raise_on_max_iterations=False,
            device=None if args.device == "none" else args.device,
            release_stage_cache=True,
            # Cold-run overlap; the library default stays False.
            prefetch_compile=bool(args.prefetch_compile),
            jacobian_retries=int(args.jacobian_retries),
            **freeb_plan.solver_kwargs,
        )
        ctl = getattr(result, "position_control", None)
        if ctl is not None:
            emit(f" POSITION CONTROL: B_Z^ctrl = {1e3 * ctl.vertical_field:.3f} mT, "
                 f"axis R = {ctl.measured[0]:.4f} m (target {ctl.target[0]:.4f} m)")
        three = getattr(result, "three_terms", None)
        if three is not None:
            res = three.residuals
            emit(f" THREE TERMS: RMS B.n {res.normal:.2e}, pressure balance {res.pressure:.2e}, "
                 f"sheet current {res.sheet_current:.2e}"
                 + ("" if three.converged else f"; not converged: {three.message}"))
    else:
        from .multigrid import solve_multigrid

        from .run_options import polish_config_from_options

        ftol_array, niter_array = _stage_overrides(inp, ftol=args.ftol, max_iter=args.max_iter)
        result = solve_multigrid(
            effective_inp,
            polish_force_balance=polish_options.polish,
            polish_config=polish_config_from_options(polish_options),
            ftol_array=ftol_array,
            niter_array=niter_array,
            restart_from=restart_source,
            mode=str(args.mode),
            verbose=verbose,
            emit=emit,
            # vmec.f/fileout.f semantics — see the free-boundary call above.
            raise_on_max_iterations=False,
            device=None if args.device == "none" else args.device,
            release_stage_cache=True,
            # Opt-in cold-run overlap; background compiler threads otherwise
            # contend with the solve and raise peak memory on constrained CPUs.
            prefetch_compile=bool(args.prefetch_compile),
            jacobian_retries=int(args.jacobian_retries),
        )
        if (polish_options.polish_fail == "warn"
                and result.polish_report is not None
                and not bool(result.polish_report.converged)):
            emit(" POLISH  : failed "
                 f"({result.polish_report.termination_reason}); "
                 "returning the unpolished equilibrium")
    solve_s = time.perf_counter() - t1

    wout_path = resolve_wout_path(input_path=input_path, outdir=outdir)
    wout_path.parent.mkdir(parents=True, exist_ok=True)
    t2 = time.perf_counter()
    wout = _write_wout_from_result(effective_inp, input_path, result, wout_path,
                                   freeb_plan=freeb_plan)
    wout_s = time.perf_counter() - t2

    if verbose:
        from .printing import termination_summary

        emit(_threed1_summary(wout), end="")
        emit(
            termination_summary(
                int(result.ier_flag), case, int(result.jacobian_resets),
                time.perf_counter() - t0,
            ),
            end="",
        )
        emit(_timing_block(read_s, solve_s, wout_s), end="")
        emit(f"\n Wrote WOUT file: {wout_path}")
        if not bool(result.converged) and result.three_terms is None:  # NITER does not limit the three-term fit
            emit("\n HINT : increase NITER or loosen FTOL")
    elif not bool(result.converged):
        # The typed termination message used to reach --quiet runs through
        # the raised convergence error.  The CLI keeps the state instead, so
        # say why the exit code is non-zero rather than exiting silently.
        from .errors import WERROR_MESSAGES

        emit(f"\n {WERROR_MESSAGES.get(int(result.ier_flag), 'UNKNOWN TERMINATION CODE')}")
        emit(f" Wrote WOUT file: {wout_path}")

    plot_dir = outdir if outdir is not None else input_path.parent
    if args.plot is not None:
        _plot_wout_file(wout_path, plot_dir, emit=emit, quiet=bool(args.quiet))
    if bool(args.booz):
        _run_booz(
            wout_path, args, plot_dir,
            plot=args.plot is not None, emit=emit, quiet=bool(args.quiet),
        )
    if bool(args.trace):
        _run_trace(wout_path, args, plot_dir, emit=emit, quiet=bool(args.quiet))
    if args.optimize_coils:
        _run_coils(wout_path, args, plot_dir, emit=emit, quiet=bool(args.quiet))
    if bool(args.turbulence):
        _run_turbulence(wout_path, args, plot_dir, emit=emit, quiet=bool(args.quiet))
    if bool(args.neoclassical):
        _run_neoclassical(wout_path, args, plot_dir, emit=emit, quiet=bool(args.quiet))
    if bool(args.alfven):
        _run_alfven(wout_path, args, plot_dir, emit=emit, quiet=bool(args.quiet))
    if bool(args.stability):
        _run_stability(wout_path, args, plot_dir, emit=emit, quiet=bool(args.quiet), solved=True)
    if not bool(result.converged):  # NITER exhaustion: wout kept, distinct code
        return int(result.ier_flag) or 1
    return 0


# ---------------------------------------------------------------------------
# Plotting / Boozer drivers
# ---------------------------------------------------------------------------


def _plot_wout_file(wout_path: Path, outdir: Path, *, emit, quiet: bool) -> None:
    from .plotting import plot_wout

    if not quiet:
        emit(f" Plotting WOUT {wout_path.name} -> {outdir}/")
    for key, path in plot_wout(wout_path, outdir=outdir).items():
        if not quiet:
            emit(f"   Saved {key}: {path}")
    # Memory policy lives here, not in the diagnostic libraries: after every
    # requested figure is on disk, release the plot-only executables (Boozer,
    # NEO, Gamma_c field lines) that an end-of-run CLI process never reuses.
    import gc

    import jax

    jax.clear_caches()
    gc.collect()


def _plot_mout_file(mout_path: Path, outdir: Path, *, emit, quiet: bool) -> None:
    from vmex.mirror.output import plot_mout

    if not quiet:
        emit(f" Plotting mirror output {mout_path.name} -> {outdir}/")
    for key, path in plot_mout(mout_path, outdir=outdir).items():
        if not quiet:
            emit(f"   Saved {key}: {path}")


def _plot_boozmn_file(boozmn_path: Path, outdir: Path, *, emit, quiet: bool) -> None:
    from .plotting import plot_boozmn

    if not quiet:
        emit(f" Plotting Boozer output {boozmn_path.name} -> {outdir}/")
    for key, path in plot_boozmn(boozmn_path, outdir=outdir).items():
        if not quiet:
            emit(f"   Saved {key}: {path}")


def _run_booz(wout_path: Path, args, outdir: Path, *, plot: bool, emit, quiet: bool) -> Path:
    from .boozer import resolve_boozmn_path, run_booz_xform

    surfaces = _parse_booz_surfaces(args.booz_surfaces)
    boozmn_path = resolve_boozmn_path(wout_path, outdir=outdir)
    if not quiet:
        emit(
            f" Running booz_xform_jax (mbooz={int(args.mbooz)}, nbooz={int(args.nbooz)}, "
            f"surfaces={'all' if surfaces is None else surfaces})"
        )
    boozmn_path = run_booz_xform(
        wout_path,
        mbooz=int(args.mbooz),
        nbooz=int(args.nbooz),
        surfaces=surfaces,
        output_path=boozmn_path,
        verbose=not quiet,
    )
    if not quiet:
        emit(f" Wrote Boozer output: {boozmn_path}")
    if plot:
        _plot_boozmn_file(boozmn_path, outdir, emit=emit, quiet=quiet)
    return boozmn_path


def _run_neoclassical(wout_path: Path, args, outdir: Path, *, emit, quiet: bool) -> Path:
    """``--neoclassical``: DKX's representative run (figure + HDF5) on one wout.

    With ``--nc-profiles`` DKX solves with those n and T profiles instead of its
    own split of the pressure, and VMEX's Redl ``<j.B>`` on the same profiles
    is drawn beside DKX's.
    """
    from .._compat import require_optional

    require_optional("dkx", "vmex --neoclassical")
    from dkx.representative import run_representative

    extra: dict[str, object] = {} if args.nc_er is None else {"er": float(args.nc_er)}
    if args.nc_profiles:
        import json

        import numpy as np

        from .bootstrap import KineticProfiles, j_dot_B_redl, redl_geometry_from_wout

        spec = json.loads(Path(args.nc_profiles).read_text())
        profiles = KineticProfiles(*(np.asarray(spec[k], dtype=float)
                                     for k in ("ne_coeffs", "Te_coeffs", "Ti_coeffs")))
        s = np.linspace(0.05, 0.95, 19)
        jdotb, _ = j_dot_B_redl(profiles, redl_geometry_from_wout(wout_path, s),
                                int(spec.get("helicity_n", 0)))
        extra.update(profiles=profiles, redl_jdotb=(s, np.asarray(jdotb)))
    out = outdir / f"{wout_path.stem.removeprefix('wout_')}_neoclassical.png"
    if not quiet:
        emit(f" DKX neoclassical transport ({args.nc_preset} preset): {wout_path.name}")
    figure = run_representative(
        wout_path, out_path=out, quick=args.nc_preset == "quick",
        full=args.nc_preset == "full", emit=None if quiet else emit, **extra)
    if not quiet:
        emit(f" Wrote neoclassical figure: {figure}")
    return figure


def _scale_label(scale: str) -> str:
    from .scaling import SCALE_TARGETS

    b_target, a_target = SCALE_TARGETS[scale]
    field = "volavgB" if scale == "volavgB" else "B00 on axis"
    return f"ARIES-CS size: {field}={b_target:g} T, Aminor_p={a_target:g} m"


class _TraceProgress:
    """``--trace`` progress on stderr: share of the horizon traced, elapsed and remaining time.

    The first chunk carries the Boozer transform and the compilation, so the
    remaining time is estimated from the chunks after it.  A terminal line is
    rewritten in place; a log gets a line per chunk.
    """

    def __init__(self) -> None:
        self.start = time.perf_counter()
        self.first: tuple[float, int] | None = None
        self.tty = sys.stderr.isatty()
        self.width = 0

    def __call__(self, done: int, total: int) -> None:
        now = time.perf_counter()
        if self.first is None:
            self.first, left = (now, done), "estimating the rest"
        elif done < total:
            rate = (done - self.first[1]) / (now - self.first[0])
            left = f"about {(total - done) / rate:.0f} s left"
        else:
            left = "done"
        line = f" traced {100 * done / total:3.0f}% of tmax, {now - self.start:.0f} s elapsed, {left}"
        # pad over the previous, possibly longer, line
        sys.stderr.write(f"\r{line:<{self.width}}" if self.tty else f"{line}\n")
        self.width = max(self.width, len(line))
        if self.tty and done == total:
            sys.stderr.write("\n")
        sys.stderr.flush()


def _run_trace(wout_path: Path, args, outdir: Path, *, emit, quiet: bool) -> None:
    """Alpha-particle tracing driver for ``--trace`` (requires ESSOS)."""
    import numpy as np

    from .plotting import plot_tracing
    from .tracing import (ENERGY_TOLERANCE, MODE_TOLERANCE, RESOLUTION_TOLERANCE, TOLERANCE, trace_alphas,
                          truncation_message)

    scale = None if args.trace_no_scale else args.scale_target
    mode_cut = MODE_TOLERANCE if args.trace_mode_cut is None else float(args.trace_mode_cut)
    tolerance = TOLERANCE if args.trace_tolerance is None else float(args.trace_tolerance)
    integrator = (f"adaptive {'Dopri8' if args.trace_method == 'adaptive8' else 'Dopri5'} at tolerance {tolerance:g}"
                  if args.trace_method.startswith("adaptive") else args.trace_method.upper())
    if not quiet:
        birth = ("volume" if args.trace_birth == "volume"
                 else f"s={float(args.trace_s):g}")
        emit(
            f" Tracing {int(args.trace_particles)} charged particles ({birth}, Boozer "
            f"guiding centre, {integrator}{', collisional' if args.collisional else ''}, "
            f"tmax={float(args.trace_tmax):.3g} s, "
            f"{'unscaled' if scale is None else _scale_label(scale)}, "
            f"mode cut {mode_cut:g} of largest amplitude)"
        )
        emit(
            "   Change with --trace-particles N, --trace-tmax T [s], --trace-s S, "
            "--trace-birth surface|volume, --collisional, --trace-mode-cut C"
        )
    try:
        result = trace_alphas(
            wout_path,
            tmax=float(args.trace_tmax),
            nparticles=int(args.trace_particles),
            s=float(args.trace_s),
            seed=int(args.trace_seed),
            timestep=args.trace_timestep,
            method=args.trace_method,
            tolerance=tolerance,
            compact=args.trace_compact,
            times_to_trace=int(args.trace_times),
            scale=scale,
            birth=args.trace_birth,
            collisions=bool(args.collisional),
            ne0=float(args.trace_ne0),
            T0_keV=float(args.trace_te0),
            mboz=int(args.mbooz),
            mode_tolerance=mode_cut,
            angle_grid=6 if args.trace_angle_grid is None else (args.trace_angle_grid or None),
            nboz=int(args.nbooz),
            progress=None if quiet else _TraceProgress(),
            energy_eV=args.trace_energy_eV, mass=args.trace_mass_kg, charge=args.trace_charge_coulomb,
            check_resolution=False,
        )
    except ValueError as exc:  # e.g. lasym equilibria
        raise VmecInputError(
            WERROR_MESSAGES[INPUT_ERROR_FLAG], hint=str(exc)
        ) from exc
    meta = result.metadata
    if not args.trace_no_resolution_check and meta["spectral_truncation"] > RESOLUTION_TOLERANCE:
        emit(f" WARNING: {truncation_message(meta['spectral_truncation'], '--trace-no-resolution-check')}")
    if not quiet:
        emit(
            f" Scaling: B_scale={meta['b_scale']:.6g}, R_scale={meta['r_scale']:.6g} "
            f"-> volavgB={meta['volavgB']:.5g} T, Aminor_p={meta['Aminor_p']:.5g} m; "
            f"dt={meta['timestep']:.3g} s, {meta['boozer_modes']} Boozer modes, "
            f"{meta['devices']} {meta['platform']} device(s)"
        )
        emit(
            f" Tracing took {meta['total_wall_time_s']:.2f} s including setup "
            f"(setup {meta['setup_time_s']:.2f} s, orbits {result.wall_time_s:.2f} s; "
            f"JAX compile {meta['compile_time_s']:.2f} s included)"
        )
        emit(
            f" Loss fraction: {100.0 * result.loss_fraction:.2f}% "
            f"\u00b1 {100.0 * result.loss_fraction_sigma:.2f}% "
            f"({result.particles_lost} of {result.nparticles} particles lost)"
        )
        if args.collisional:
            emit(f" Thermalized: {result.particles_thermalized}")
        emit(f" Solver failures: {result.particles_failed}")
        energy = float(np.max(result.energy_error, initial=0.0))
        if energy <= ENERGY_TOLERANCE:
            emit(f" Max energy error: {energy:.1e} (converged, below {ENERGY_TOLERANCE:g})")
        else:
            tighter = (f"--trace-tolerance {0.1 * result.metadata['tolerance']:.0e}"
                       if result.metadata.get("tolerance") else
                       f"--trace-timestep {0.5 * result.metadata['timestep']:.3g}")
            emit(f" Max energy error: {energy:.1e}, above {ENERGY_TOLERANCE:g}: the orbits are not converged. "
                 f"Rerun with {tighter}")
    label = wout_path.stem.removeprefix("wout_")
    outdir.mkdir(parents=True, exist_ok=True)
    written = dict(zip(("json", "npz"), result.save(outdir / label)))
    written.update(plot_tracing(result, outdir, name=label))
    for key, path in written.items():
        if not quiet:
            emit(f"   Saved {key}: {path}")


def _run_coils(wout_path: Path, args, outdir: Path, *, emit, quiet: bool) -> None:
    """Coil optimization driver for ``--coils`` (requires ESSOS)."""
    from .coils import COILS_PER_HALF_PERIOD, MAXEVAL, ORDER, optimize_coils
    from .plotting import plot_coils
    from .problem import _run_with_progress

    count = COILS_PER_HALF_PERIOD if args.coils_count is None else args.coils_count
    order = ORDER if args.coils_order is None else args.coils_order
    max_evaluations = MAXEVAL if args.coils_max_evaluations is None else args.coils_max_evaluations
    if not quiet:
        emit(
            f" Optimizing {count} coils per half period of order {order} for {wout_path.name} "
            f"(L-BFGS-B, evaluation budget {max_evaluations})"
        )
    try:
        result = optimize_coils(
            wout_path, coils_per_half_period=count, order=order, max_evaluations=max_evaluations,
            max_length=args.coils_max_length, max_curvature=args.coils_max_curvature,
            min_coil_distance=args.coils_min_distance, min_surface_distance=args.coils_min_surface_distance,
            initial_radius=args.coils_initial_radius, progress=None if quiet else sys.stdout,
        )
    except ImportError as exc:
        raise VmecInputError("MISSING OR OUTDATED DEPENDENCY", hint=str(exc)) from exc
    except ValueError as exc:  # lasym equilibria, nonpositive options
        raise VmecInputError(WERROR_MESSAGES[INPUT_ERROR_FLAG], hint=str(exc)) from exc
    except RuntimeError as exc:  # a non-finite objective
        raise VmecInputError("COIL OPTIMIZATION FAILED", hint=str(exc)) from exc
    s = result.summary
    if not quiet:
        lengths, curvatures = s["lengths_m"], s["max_curvatures_per_m"]
        emit(
            f" Optimization took {s['total_wall_time_s']:.2f} s (optimization {s['optimize_time_s']:.2f} s, JAX compile "
            f"{s['compile_time_s']:.2f} s included) on {s['platform']}."
        )
        emit(f" |B.n|/|B| on the boundary: mean {s['mean_abs_B_dot_n_over_B']:.3g}, max {s['max_abs_B_dot_n_over_B']:.3g}")
        emit(
            f" Coil length: {min(lengths):.4g} to {max(lengths):.4g} m (limit {s['settings']['max_length_m']:.4g}); "
            f"max curvature {max(curvatures):.4g} 1/m (limit {s['settings']['max_curvature_per_m']:.4g})"
        )
        emit(
            f" Min coil-coil distance: {s['min_coil_coil_distance_m']:.4g} m (limit {s['settings']['min_coil_distance_m']:.4g}); "
            f"min coil-boundary distance: {s['min_coil_boundary_distance_m']:.4g} m "
            f"(limit {s['settings']['min_surface_distance_m']:.4g}); linking number {s['linking_number']}"
        )
        emit(f" Coil penetration check: {s['coils_with_samples_inside_boundary']} of {s['coils']} coils "
             "have sampled points inside the plasma boundary.")
        emit(
            f" On-axis |B|: {s['coil_on_axis_B_T']:.5g} T from the coils against {s['on_axis_B_T']:.5g} T in the wout "
            f"(direction cosine {s['on_axis_B_direction_cosine']:.4f}), from currents of up to "
            f"{max(abs(c) for c in s['currents_A']):.4g} A"
        )
    label = wout_path.stem.removeprefix("wout_")
    outdir.mkdir(parents=True, exist_ok=True)
    stem = outdir / label
    coils_path, summary_path = result.save(stem)
    boundary_vtk, coils_vtk = result.save_vtk(stem)
    if not quiet:
        emit(f"   Saved coils: {coils_path}")
        emit(f"   Saved summary: {summary_path}")
        emit(f"   Saved boundary VTK: {boundary_vtk}")
        emit(f"   Saved coils VTK: {coils_vtk}")
    figures = _run_with_progress(
        lambda: plot_coils(result, outdir, name=label),
        action=" Rendering coil figures", complete=" Coil figures rendered", progress=not quiet, report_interval=5.0,
    )
    if not quiet:
        for key, path in figures.items():
            emit(f"   Saved {key}: {path}")


def _run_turbulence(wout_path: Path, args, outdir: Path, *, emit, quiet: bool) -> None:
    """Gyrokinetic driver for ``--turbulence`` (requires GKX)."""
    from .gk_run import TurbulenceSettings, run_turbulence

    extra = {} if args.turbulence_tmax is None else {"t_max": float(args.turbulence_tmax)}
    cfg = TurbulenceSettings(
        s=float(args.turbulence_s), alpha=float(args.turbulence_alpha),
        tprim=float(args.turbulence_gradients[0]), fprim=float(args.turbulence_gradients[1]),
        kinetic_electrons=bool(args.turbulence_kinetic_electrons), **extra,
    )
    run_turbulence(wout_path, outdir, cfg, emit=(lambda *a, **k: None) if quiet else emit)


def _run_alfven(wout_path: Path, args, outdir: Path, *, emit, quiet: bool) -> None:
    """``--alfven`` driver (requires ALFVEX)."""
    from .alfven_run import run_alfven

    try:
        run_alfven(wout_path, outdir, config=args.alfven_config, density=args.alfven_density,
                   ion_mass=args.alfven_ion_mass, emit=(lambda *a, **k: None) if quiet else emit)
    except ValueError as exc:  # a case file with unknown keys, or a grid ALFVEX rejects
        grid = re.search(r"\b(ntheta|nzeta)\b", str(exc)) and not args.alfven_config
        raise VmecInputError(WERROR_MESSAGES[INPUT_ERROR_FLAG], hint=(
            f"{exc}; set it in the [run] table of an --alfven-config case file" if grid
            else f"--alfven-config: {exc}" if args.alfven_config else str(exc))) from exc


def _run_stability(wout_path: Path, args, outdir: Path, *, emit, quiet: bool, solved: bool = False) -> None:
    """``--stability`` driver (requires agnimhd); a WOUT this run did not solve is re-converged first."""
    from .agni import run_stability

    outdir.mkdir(parents=True, exist_ok=True)
    try:
        run_stability(wout_path, outdir, families=args.stability_families, resolution=args.stability_resolution,
                      reconverge=not (solved or args.stability_no_reconverge), ballooning=args.stability_ballooning,
                      emit=(lambda *a, **k: None) if quiet else emit)
    except ImportError as exc:
        raise VmecInputError("MISSING OR OUTDATED OPTIONAL DEPENDENCY", hint=str(exc)) from exc
    except (ValueError, NotImplementedError) as exc:  # a family out of range, or lasym/lflip/APHI
        raise VmecInputError(WERROR_MESSAGES[INPUT_ERROR_FLAG], hint=f"--stability: {exc}") from exc


# ---------------------------------------------------------------------------
# Bundled quick-start case (--test)
# ---------------------------------------------------------------------------


def _copy_test_input(outdir: Path) -> Path:
    """Copy the packaged quick-start deck into ``outdir`` (quick-start ftol)."""
    outdir.mkdir(parents=True, exist_ok=True)
    dst = outdir / _TEST_INPUT_NAME
    resource = resources.files("vmex").joinpath("resources").joinpath(_TEST_INPUT_NAME)
    with resources.as_file(resource) as src:
        shutil.copyfile(src, dst)
    text = dst.read_text()
    replacement = f"FTOL_ARRAY  = {_TEST_FTOL:.0e}"
    new_text, count = re.subn(r"(?im)^\s*FTOL_ARRAY\s*=.*$", f"  {replacement}", text, count=1)
    if count:
        dst.write_text(new_text)
    return dst


def _run_bundled_test(args, parser: argparse.ArgumentParser, *, emit) -> int:
    """Solve + wout + plots for the packaged quick-start case."""
    if args.input is not None:
        parser.error("--test does not take an input path")
    if args.plot is not None:
        parser.error("--test and --plot are mutually exclusive")

    outdir = (
        Path(args.outdir).expanduser().resolve()
        if args.outdir
        else Path.cwd().resolve() / "vmex_test"
    )
    input_path = _copy_test_input(outdir)
    wout_path = resolve_wout_path(input_path=input_path, outdir=outdir)
    plot_dir = outdir / "figures"
    quiet = bool(args.quiet)

    if not quiet:
        emit("vmec bundled test")
        emit("-----------------")
        emit("Quick-start run of the packaged fixed-boundary QH warm-start input.")
        emit(f"1. Wrote the VMEC input file to: {input_path}")
        emit("2. Solving the equilibrium and writing the WOUT file.")
        emit("")
        emit("Equivalent manual command:")
        emit(f"  vmec {input_path} --outdir {outdir}")
        emit("")

    rc = _solve_input_file(args, input_path, outdir, emit=emit)
    if rc != 0:  # pragma: no cover - _solve_input_file raises instead
        return rc

    if not quiet:
        emit("")
        emit(f"3. Wrote the WOUT file to: {wout_path}")
        emit(f"4. Plotting the WOUT file into: {plot_dir}")
        emit("")
        emit("Equivalent manual plotting command:")
        emit(f"  vmec --plot {wout_path} --outdir {plot_dir}")
        emit("")
    plot_dir.mkdir(parents=True, exist_ok=True)
    _plot_wout_file(wout_path, plot_dir, emit=emit, quiet=quiet)
    if not quiet:
        emit("")
        emit("Bundled test complete: inspect the input, WOUT file, and figures above.")
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _scaled_path(path: Path, outdir: Path | None) -> Path:
    directory = path.parent if outdir is None else outdir
    if path.suffix.lower() in (".json", ".nc"):
        name = f"{path.stem}_scaled{path.suffix}"
    else:
        name = f"{path.name}_scaled"
    return directory / name


def _scale_file(args, input_path: Path, outdir: Path | None, *, emit) -> int:
    """Scale one parsed input or WOUT and write a sibling artifact."""
    from dataclasses import replace
    from math import isfinite

    from .scaling import (
        aries_cs_input_scales,
        aries_cs_scales,
        scale_input,
        scale_mgrid,
        scale_wout,
    )

    factors = list(args.scale_factors)
    if len(factors) not in (0, 2):
        raise VmecInputError(
            WERROR_MESSAGES[INPUT_ERROR_FLAG],
            hint="--scale takes either no factors or B_scale R_scale",
        )
    if factors and (
        not all(isfinite(factor) for factor in factors)
        or any(factor <= 0.0 for factor in factors)
    ):
        raise VmecInputError(
            WERROR_MESSAGES[INPUT_ERROR_FLAG],
            hint="B_scale and R_scale must be finite and positive",
        )
    output = _scaled_path(input_path, outdir)
    output.parent.mkdir(parents=True, exist_ok=True)

    if _is_wout_path(input_path):
        from .wout import read_wout, write_wout

        wout = read_wout(input_path)
        b_scale, r_scale = factors or aries_cs_scales(wout, args.scale_target)
        write_wout(
            output,
            scale_wout(wout, b_scale=b_scale, r_scale=r_scale),
        )
    else:
        inp = _read_input(input_path)
        mgrid_path = None
        if inp.lfreeb:
            mgrid_name = str(inp.mgrid_file).strip().strip("'\"")
            if mgrid_name.upper() == _DIRECT_COILS or args.coils:
                raise VmecInputError(
                    WERROR_MESSAGES[INPUT_ERROR_FLAG],
                    hint="scale the direct-coil geometry and currents before tabulation",
                )
            mgrid_path = Path(mgrid_name).expanduser()
            if not mgrid_path.is_absolute():
                mgrid_path = (input_path.parent / mgrid_path).resolve()
            if not mgrid_path.is_file():
                raise VmecInputError(
                    WERROR_MESSAGES[INPUT_ERROR_FLAG],
                    hint=f"mgrid file not found: {mgrid_path}",
                )

        probe = None
        if factors:
            b_scale, r_scale = factors
        else:
            b_scale, r_scale, probe = aries_cs_input_scales(
                inp,
                args.scale_target,
                mgrid_path=mgrid_path,
                device=None if args.device == "none" else args.device,
            )
        scaled = scale_input(inp, b_scale=b_scale, r_scale=r_scale)

        if mgrid_path is not None:
            from .mgrid import read_mgrid, write_mgrid

            mgrid_output = _scaled_path(mgrid_path, output.parent)
            write_mgrid(
                mgrid_output,
                scale_mgrid(
                    read_mgrid(mgrid_path),
                    b_scale=b_scale,
                    r_scale=r_scale,
                ),
            )
            scaled = replace(scaled, mgrid_file=mgrid_output.name)
            if not args.quiet:
                emit(f" Wrote scaled mgrid: {mgrid_output}")

        if input_path.suffix.lower() == ".json":
            scaled.to_json(output)
        else:
            scaled.to_indata(output)
        if probe is not None and not args.quiet:
            emit(
                f" ARIES-CS probe: ns={probe.coarse_ns},{probe.fine_ns}; "
                f"{'volavgB' if probe.target == 'volavgB' else 'B00(axis)'}="
                f"{probe.field:.8g} T (change {probe.field_relative_change:.2e}), "
                f"Aminor_p={probe.aminor:.8g} m "
                f"(change {probe.aminor_relative_change:.2e})"
            )

    if not args.quiet:
        emit(
            f" Applied B_scale={b_scale:.12g}, R_scale={r_scale:.12g}\n"
            f" Wrote scaled file: {output}"
        )
    return 0


def _solve_mirror_file(input_path: Path, outdir: Path | None, *, plot: bool, emit, quiet: bool) -> int:

    from vmex.mirror.free_boundary import solve_mirror_file

    directory = outdir if outdir is not None else input_path.parent
    solution = solve_mirror_file(input_path, outdir=directory)
    mout_path = directory / f"mout_{case_from_input(input_path)}.nc"
    if not quiet:
        summary = solution.summary()
        emit(
            f" Mirror {'free' if solution.input.lfreeb else 'fixed'} boundary: converged={summary['converged']} "
            f"after {summary['iterations']} iterations, variational force {summary['variational_max']:.2e}, "
            f"B(axis, centre) = {summary['axis_field_center']:.6g} T, R_m,axis = {summary['R_m_axis']}\n"
            f" Wrote {mout_path}"
        )
    if plot:
        _plot_mout_file(mout_path, directory, emit=emit, quiet=quiet)
    return 0


def _dispatch(args, parser: argparse.ArgumentParser, *, emit) -> int:
    if args.scale_factors and not args.scale:
        parser.error("scale factors require --scale")
    if bool(args.doctor):
        if args.input is not None:
            parser.error("--doctor does not take an input path")
        from ..doctor import main as doctor_main

        return int(doctor_main())
    if bool(args.stability) and args.stability_ballooning == "off":  # before a solve nothing could analyse
        from .agni import require_agnimhd

        try:
            require_agnimhd()
        except ImportError as exc:
            raise VmecInputError("MISSING OR OUTDATED OPTIONAL DEPENDENCY", hint=str(exc)) from exc

    if bool(args.test):
        return _run_bundled_test(args, parser, emit=emit)

    plot_requested = args.plot is not None
    target_arg = args.input
    if args.plot not in (None, _PLOT_AUTO):
        if args.input is not None:
            parser.error("provide the target either as --plot PATH or as a positional input, not both")
        target_arg = args.plot
    if args.plot == _PLOT_AUTO and target_arg is None:
        parser.error("--plot requires a PATH or a positional input")
    if target_arg is None:
        parser.error("provide a VMEC input file, a wout_*.nc/mout_*.nc/boozmn_*.nc file, or --test/--doctor")

    input_path = Path(target_arg).expanduser().resolve()
    if not input_path.exists():
        raise VmecInputError(
            WERROR_MESSAGES[INPUT_ERROR_FLAG],
            hint=f"input file not found: {input_path}",
        )

    outdir = Path(args.outdir).expanduser().resolve() if args.outdir else None
    plot_outdir = outdir if outdir is not None else input_path.parent
    quiet = bool(args.quiet)

    if args.to_input:
        if (not _is_wout_path(input_path) or plot_requested or args.booz or args.trace
                or args.neoclassical or args.scale or args.optimize_coils):
            parser.error("--to-input requires a WOUT path and no other operation")
        from .input import VmecInput

        case = input_path.stem.removeprefix("wout_")
        target = (outdir or input_path.parent) / f"input.{case}"
        if target.exists():
            target = target.with_name(target.name + "_from_wout")
        if target.exists():
            raise VmecInputError(WERROR_MESSAGES[INPUT_ERROR_FLAG],
                                 hint=f"refusing to overwrite existing input: {target}")
        try:
            VmecInput.from_wout(input_path).to_indata(target)
        except ValueError as exc:
            raise VmecInputError(WERROR_MESSAGES[INPUT_ERROR_FLAG], hint=str(exc)) from exc
        if not quiet:
            emit(f" Wrote reconstructed VMEC input: {target}")
        return 0

    if bool(args.scale):
        if plot_requested or args.booz or args.trace or args.neoclassical or args.test:
            parser.error("--scale cannot be combined with --plot, --booz, --trace, "
                         "--neoclassical, or --test")
        if args.optimize_coils and not _is_wout_path(input_path):
            parser.error("--scale with --coils needs a wout_*.nc input")
        rc = _scale_file(args, input_path, outdir, emit=emit)
        if not args.optimize_coils:
            return rc
        input_path = _scaled_path(input_path, outdir)  # optimize the coils of the scaled equilibrium

    if (_is_boozmn_path(input_path) or _is_mout_path(input_path)) and (
            args.trace or args.neoclassical or args.optimize_coils):
        parser.error("--trace, --coils and --neoclassical require toroidal wout_*.nc inputs")
    if _is_boozmn_path(input_path):
        if not plot_requested:
            parser.error("boozmn_*.nc inputs are plot-only; use --plot boozmn_*.nc")
        _plot_boozmn_file(input_path, plot_outdir, emit=emit, quiet=quiet)
        return 0

    if _is_mout_path(input_path):
        if not plot_requested:
            parser.error("mout_*.nc inputs are plot-only; use --plot mout_*.nc")
        if bool(args.booz):
            parser.error("Boozer transforms require toroidal wout_*.nc inputs")
        _plot_mout_file(input_path, plot_outdir, emit=emit, quiet=quiet)
        return 0

    if _is_wout_path(input_path):
        if not (plot_requested or args.booz or args.trace or args.optimize_coils or args.turbulence
                or args.neoclassical or args.alfven or args.stability):
            parser.error("wout_*.nc inputs require --plot, --booz, --trace, --coils, --turbulence, "
                         "--neoclassical, --alfven, and/or --stability")
        if plot_requested:
            _plot_wout_file(input_path, plot_outdir, emit=emit, quiet=quiet)
        if bool(args.booz):
            _run_booz(input_path, args, plot_outdir, plot=plot_requested, emit=emit, quiet=quiet)
        if bool(args.trace):
            _run_trace(input_path, args, plot_outdir, emit=emit, quiet=quiet)
        if args.optimize_coils:
            _run_coils(input_path, args, plot_outdir, emit=emit, quiet=quiet)
        if bool(args.turbulence):
            _run_turbulence(input_path, args, plot_outdir, emit=emit, quiet=quiet)
        if bool(args.neoclassical):
            _run_neoclassical(input_path, args, plot_outdir, emit=emit, quiet=quiet)
        if bool(args.alfven):
            _run_alfven(input_path, args, plot_outdir, emit=emit, quiet=quiet)
        if bool(args.stability):
            _run_stability(input_path, args, plot_outdir, emit=emit, quiet=quiet)
        return 0

    from vmex.mirror.free_boundary import is_mirror_input

    if is_mirror_input(input_path):
        if args.booz or args.trace or args.neoclassical or args.optimize_coils:
            parser.error("--booz, --trace, --coils and --neoclassical require toroidal inputs, not &MIRROR decks")
        return _solve_mirror_file(input_path, outdir, plot=plot_requested, emit=emit, quiet=quiet)

    from .desc import is_desc_file, write_desc_input

    if is_desc_file(input_path):
        input_path = write_desc_input(input_path, outdir, tolerance=args.desc_tol)
        if not quiet:
            emit(f" Wrote DESC-derived VMEC input: {input_path}")
    return _solve_input_file(args, input_path, outdir, emit=emit)


_COIL_OPTIONS = ("coils_count", "coils_order", "coils_initial_radius", "coils_max_evaluations", "coils_max_length",
                 "coils_max_curvature", "coils_min_distance", "coils_min_surface_distance")


def _normalize_coils(args, parser: argparse.ArgumentParser) -> None:
    """Tell ``--coils`` without a path (optimize coils) from ``--coils PATH`` (a free-boundary field).

    Sets ``args.optimize_coils``; ``vmex --coils wout_*.nc`` takes the wout as the input, as ``--plot`` does.
    """
    args.optimize_coils = args.coils == _OPTIMIZE_COILS
    if args.optimize_coils:
        args.coils = None
    elif args.coils is not None and args.input is None and _is_wout_path(Path(args.coils)):
        args.input, args.coils, args.optimize_coils = args.coils, None, True
    elif args.coils is not None and args.input is not None and _is_wout_path(Path(args.input)):
        parser.error("--coils takes no path with a wout_*.nc input: it optimizes new coils (--outdir sets where they go)")
    if not args.optimize_coils and any(getattr(args, name) is not None for name in _COIL_OPTIONS):
        parser.error("these coil options require --coils")


def _trace_cpu_devices() -> int:
    """Usable cores, or only the performance cores where efficiency cores are fewer."""
    import subprocess

    from .parallel import available_cpus

    cores = available_cpus()
    try:
        performance, efficiency = (int(subprocess.run(
            ["sysctl", "-n", f"hw.perflevel{level}.physicalcpu"],
            capture_output=True, text=True, check=True, timeout=5).stdout) for level in (0, 1))
    except Exception:  # not Apple silicon
        return max(1, cores)
    return max(1, performance if efficiency < performance else cores)


def _split_host_devices() -> None:
    """Give JAX one CPU device per usable core, so ESSOS shards ``--trace``.

    Measured 4.6x on 10 cores.  Runs before the backend starts; a device
    count already set through ``XLA_FLAGS`` or ``JAX_NUM_CPU_DEVICES`` wins.
    GPU hosts keep tracing on the GPU, since ESSOS shards over
    ``jax.devices()``, the default backend.  On Linux the count is the cores
    this process may run on (:func:`~vmex.core.parallel.available_cpus`).  On
    Apple silicon the shards run in lockstep, so a slower efficiency core
    sets the pace: only performance cores are used unless efficiency cores
    are at least as many (M4, 4 + 6 cores: all 10 are 1.7x faster than 4).
    """
    import jax

    if ("host_platform_device_count" in os.environ.get("XLA_FLAGS", "")
            or jax.config.jax_num_cpu_devices > 0):
        return
    try:
        jax.config.update("jax_num_cpu_devices", _trace_cpu_devices())
    except Exception:  # pragma: no cover - backend already initialised
        pass


#: Largest ``mnmax * ns`` for which the command runs a CPU solve on one L3
#: cache domain (see :func:`_cpu_cache_domain_pays`).  On 32 cores of an AMD
#: EPYC 7763 node (four L3 domains) one domain was 22-47% faster per iteration
#: up to 512 modes at ns = 99 (51k), and 19% slower at 1152 modes, ns = 201 (232k).
_CACHE_DOMAIN_MAX_SIZE = 100_000


def _cpu_cache_domain_pays(args) -> bool:
    """Whether this command run should compute on one L3 cache domain.

    The command owns its process and reads the deck before JAX starts, so it
    can choose what a library call must not: for a CPU solve up to
    :data:`_CACHE_DOMAIN_MAX_SIZE` (``mnmax * ns``), XLA's threads start on
    one L3 domain (:func:`vmex._compat._pin_cache_domain`, which also leaves
    any user choice of threads alone).  Never for GPU solves, MPI launches,
    tracing, or a CPU mask the user narrowed outside a batch scheduler.
    """
    from .input import VmecInput

    if (args.trace or args.doctor or args.test or args.plot is not None or args.input is None
            or any(getattr(args, flag, None) for flag in _FLAG_PACKAGES)   # other codes run in-process
            or os.environ.get("VMEX_CPU_CACHE_DOMAIN", "").strip().lower() in ("0", "false", "no", "off")
            or args.device not in ("auto", "cpu", "none")
            or any(os.environ.get(k) for k in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK"))
            or int(os.environ.get("SLURM_NTASKS", "1") or 1) > 1
            or not hasattr(os, "sched_getaffinity")):
        return False
    if args.device != "cpu":
        # JAX can be directed to an accelerator before its device node is visible.
        platforms = os.environ.get("JAX_PLATFORMS", "").strip().lower()
        platform = os.environ.get("JAX_PLATFORM_NAME", "").strip().lower()
        if platforms != "cpu" and (
            platforms or platform not in ("", "cpu")
            or any(os.path.exists(node) for node in ("/dev/nvidiactl", "/dev/kfd", "/dev/dxg"))
        ):
            return False
    if "SLURM_JOB_ID" not in os.environ and len(os.sched_getaffinity(0)) < (os.cpu_count() or 1):
        return False
    try:
        inp = VmecInput.from_file(str(Path(args.input).expanduser()))
        mnmax = int(inp.ntor) + 1 + (int(inp.mpol) - 1) * (2 * int(inp.ntor) + 1)
        return mnmax * max(int(n) for n in inp.ns_array) <= _CACHE_DOMAIN_MAX_SIZE
    except Exception:       # not a VMEC deck (wout, mout, ...): nothing to size
        return False


#: Package each post-solve flag needs, checked before the solve (--coils is checked at setup).
_FLAG_PACKAGES = {"trace": ("essos", "alpha-particle tracing"),
                  "turbulence": ("gkx", "vmex --turbulence"), "neoclassical": ("dkx", "vmex --neoclassical"),
                  "alfven": ("alfvex", "vmex --alfven")}

#: Options that act only with the flag they belong to (dest prefixes).
_OPTION_GROUPS = {"trace": ("trace_", "collisional"), "turbulence": ("turbulence_",),
                  "neoclassical": ("nc_",), "alfven": ("alfven_",), "booz": ("booz_",)}


def _check_device(device: str) -> None:
    """Refuse an explicit accelerator that JAX cannot see, before any work."""
    if device not in ("gpu", "cuda", "rocm", "tpu"):
        return
    import jax

    try:
        jax.local_devices(backend="tpu" if device == "tpu" else "gpu")
    except RuntimeError:
        found = ", ".join(sorted({d.platform for d in jax.devices()}))
        raise VmecInputError(
            f"NO {device.upper()} DEVICE",
            hint=(f"--device {device}: JAX sees only {found} devices. Install a JAX build for the "
                  "accelerator (https://docs.jax.dev/en/latest/installation.html), or use "
                  "--device auto, which runs on the CPU when there is no accelerator")) from None


def main(argv: list[str] | None = None) -> int:
    """Run the ``vmec`` command-line entry point (zero-crash).

    Cold-run compile scheduling: the first-ever run of a configuration is
    served by the multigrid compile prefetch (rung k+1's executable is
    built on a background thread while rung k iterates, see
    :func:`vmex.core.multigrid.solve_multigrid`).  SECONDARY to that, the
    persistent XLA compilation cache, enabled package-wide on import in
    the CPU-fingerprinted ``$XDG_CACHE_HOME/vmex/jax_cache/<fingerprint>``
    directory (``vmex._compat``, knobs ``VMEX_COMPILATION_CACHE*`` /
    ``JAX_COMPILATION_CACHE_DIR``), makes repeat processes of the same
    configuration skip compilation entirely.
    """
    from .._compat import _pin_cache_domain, configure

    configure()  # the command's JAX settings: float64, cache, sync CPU dispatch
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        import difflib

        close = difflib.get_close_matches(unknown[0].split("=")[0], parser._option_string_actions, n=1)
        parser.error(f"unrecognized arguments: {' '.join(unknown)}"
                     + (f" (did you mean {close[0]}?)" if close else ""))
    _normalize_coils(args, parser)
    for flag, prefixes in _OPTION_GROUPS.items():
        used = [d for d in vars(args) if d.startswith(prefixes) and getattr(args, d) != parser.get_default(d)]
        if used and not getattr(args, flag):
            parser.error(f"--{used[0].replace('_', '-')} applies only with --{flag}")
    if _cpu_cache_domain_pays(args):
        _pin_cache_domain()     # the command's own choice: announced only when it applies
    if bool(args.trace):
        _split_host_devices()
    # Flushing sink: with stdout redirected to a file (cluster batch logs),
    # the default block buffering can hide hours of iteration rows and
    # compile notices; every CLI line must reach the file immediately.
    from .printing import emit_flushed as emit

    from .._compat import OptionalDependencyError, require_optional

    try:
        _check_device(args.device)
        for flag, (package, feature) in _FLAG_PACKAGES.items():  # before any solve
            if getattr(args, flag):
                require_optional(package, feature)
        return _dispatch(args, parser, emit=emit)
    except OptionalDependencyError as exc:
        err = VmecInputError("MISSING OR OUTDATED DEPENDENCY", hint=str(exc))
    except BrokenPipeError:  # the reader closed early (vmex ... | head): stop quietly
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 141
    except OSError as exc:  # unreadable, missing or non-netCDF file, permissions, full disk
        err = VmecInputError("CANNOT READ OR WRITE A FILE", hint=f"{type(exc).__name__}: {exc}")
    except VmecError as exc:
        err = exc
    emit(f"\n {err.message}\n")
    if err.hint:
        emit(f" HINT : {err.hint}")
    code = int(err.ier_flag)
    return code if code != 0 else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
