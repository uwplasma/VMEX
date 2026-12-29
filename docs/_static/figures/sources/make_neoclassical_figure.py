#!/usr/bin/env python3
"""Regenerate ``readme_neoclassical_output.webp``, the README ``--neoclassical`` figure.

Solves the bundled Landreman-Paul QA beta = 2.5 % bootstrap deck and runs the
README command ``vmex --neoclassical --nc-profiles ...`` (default preset, DKX)
on its WOUT, with a prescribed ``E_r`` to skip the search for the ambipolar one:
nothing drawn from this run depends on it.  The monoenergetic panels, ``|B|``,
the Redl and the equilibrium's current come from the ``*_neoclassical.h5`` it
writes.  DKX's own current is solved again on a finer grid at the radial electric
fields in ``FIELDS``: the ambipolar field and the fluxes at it still depend on
the grid, the current much less.  Needs ``pip install "vmex[neoclassical]"``
and a GPU with 10 GB: 28 min on an RTX A4000, 19 of them for the 20 solves of the
finer grid.  On 4 CPU cores each of those takes 4 to 8 min.

Usage::

    python docs/_static/figures/sources/make_neoclassical_figure.py
"""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import dkx.representative as dkx  # noqa: E402

from vmex.core.bootstrap import KineticProfiles  # noqa: E402
from vmex.core.cli import main as vmex  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
CASE = "LandremanPaul2021_QA_beta2p5_bootstrap"
DECK = REPO / "examples" / "data" / f"input.{CASE}"
PROFILES = REPO / "examples" / "data" / f"kinetic_profiles.{CASE}.json"
OUT = REPO / "docs" / "_static" / "figures" / "readme_neoclassical_output.webp"

GRID = {"n_theta": 29, "n_zeta": 39, "n_xi": 48, "n_x": 6}
#: Prescribed fields E_r [kV/m] per surface r/a: first the one the default preset
#: finds, where the point is drawn, then one beside it and the ends of DKX's scan.
#: None of them is the ambipolar field of the finer grid.
FIELDS = {
    0.25: (-13.583, -11.166, -56.7, 9.45),
    0.40: (-29.065, -31.482, -56.7, 9.45),
    0.55: (-20.662, -18.244, -56.7, 9.45),
    0.70: (-23.813, -26.231, -56.7, 9.45),
    0.85: (-48.348, -50.765, -56.7, 9.45),
}
#: No range is drawn here: at -56.7 kV/m the current changes by 40 % between 6
#: and 8 speed points.
UNRESOLVED = (0.25,)

d: dict[str, np.ndarray] = {}
spec = json.loads(PROFILES.read_text())
profiles = KineticProfiles(*(np.asarray(spec[k], dtype=float) for k in ("ne_coeffs", "Te_coeffs", "Ti_coeffs")))
with tempfile.TemporaryDirectory() as tmp:
    assert vmex([str(DECK), "--outdir", tmp, "--quiet"]) == 0
    wout = Path(tmp) / f"wout_{CASE}.nc"
    assert vmex([str(wout), "--neoclassical", "--nc-profiles", str(PROFILES),
                 "--nc-er", "-20", "--outdir", tmp, "--quiet"]) == 0
    with h5py.File(Path(tmp) / f"{CASE}_neoclassical.h5") as h5:
        h5.visititems(lambda name, obj: d.update({name: np.asarray(obj)})
                      if isinstance(obj, h5py.Dataset) else None)
    dkx.DEFAULT_RESOLUTION_PROFILE = GRID
    current = []
    for surface, fields in FIELDS.items():
        rows = [dkx.radial_profiles(wout, surfaces=(surface,), profiles=profiles, er=er)[0] for er in fields]
        assert all(q["resolution"] == GRID and not q["uncertified_er"] for q in rows)
        current.append([q["bootstrap_kA_m2"] / 1e3 for q in rows])
        print(f"r/a = {surface}: " + ", ".join(f"{j:.3f} at {er:g}" for j, er in zip(current[-1], fields)) + " kV/m")
current = np.array(current)

plt.rcParams.update({"font.size": 13, "axes.titlesize": 13, "legend.fontsize": 11,
                     "axes.grid": True, "grid.alpha": 0.3})
fig = plt.figure(figsize=(14, 7.4), layout="constrained")
grid = fig.add_gridspec(2, 6)
mono = [fig.add_subplot(grid[0, 2 * i : 2 * i + 2]) for i in range(3)]
nu, e_star = d["monoenergetic/nu_prime"], d["monoenergetic/e_star"]
for e in np.unique(e_star):
    for a, key in zip(mono, ("D11", "D31", "D33")):
        a.plot(nu[e_star == e], np.abs(d[f"monoenergetic/{key}"][e_star == e]), "o-", ms=4,
               label=f"$E^*$ = {e:g}")
for a, key, what in zip(mono, ("11", "31", "33"), ("radial", "bootstrap", "parallel")):
    a.set(xscale="log", yscale="linear" if key == "31" else "log", xlabel=r"collisionality $\nu'$",
          ylabel=rf"$|D_{{{key}}}^*|$", title=f"monoenergetic $D_{{{key}}}^*$ ({what})")
mono[0].legend()
a = fig.add_subplot(grid[1, :2])
m = a.contourf(d["geometry/zeta"], d["geometry/theta"], d["geometry/BHat"], 24, cmap="viridis")
fig.colorbar(m, ax=a, label="|B| [T]")
a.set(xlabel=r"$\zeta$ [rad]", ylabel=r"$\theta$ [rad]", title="|B| on the r/a = 0.5 surface")
a = fig.add_subplot(grid[1, 2:])
r = np.array(list(FIELDS))
assert np.allclose(r, d["profiles/r"])
point, low, high = current[:, 0], current.min(axis=1), current.max(axis=1)
low[np.isin(r, UNRESOLVED)] = high[np.isin(r, UNRESOLVED)] = np.nan
a.errorbar(r, point, yerr=[point - low, high - point], fmt="o-", capsize=6, lw=1.8,
           label=r"DKX at prescribed $E_r$, bar: range from -57 to 9 kV/m")
for key, label, style in (("jdotb_redl_kA_m2", "Redl, same profiles", "v-."),
                          ("jdotb_vmec_kA_m2", "VMEX equilibrium", "^:")):
    a.plot(r, d[f"profiles/{key}"] / 1e3, style, label=label)
a.annotate("no range: not resolved\nat -57 kV/m", (r[0], point[0]), xytext=(r[0] + 0.015, point[0] - 1.55),
           fontsize=11, arrowprops={"arrowstyle": "-", "color": "0.4"})
a.set(xlabel="r/a", ylabel=r"$\langle j\cdot B\rangle/\langle B^2\rangle^{1/2}$ [MA/m$^2$]",
      title="bootstrap current", ylim=(-7.6, -1.8))
a.legend(loc="lower left")
fig.suptitle(r"QA, $\beta$ = 2.5 %: $n_e$ = 2.4e20 m$^{-3}$, $T_e = T_i$ = 9.45 keV on axis (DKX)")
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=100)
Image.open(buf).convert("RGB").resize((1100, round(1100 * 7.4 / 14)), Image.LANCZOS).save(
    OUT, "WEBP", quality=40, method=6)
print(f"wrote {OUT}")
