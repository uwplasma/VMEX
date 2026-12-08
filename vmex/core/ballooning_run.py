"""Infinite-n ideal-ballooning check of ``vmex --stability``: a table, ``<case>_ballooning.png`` and ``.npz``.

:func:`run_ballooning` evaluates :func:`vmex.core.stability.ballooning_lambda`
on a radial scan of flux surfaces, finds the most unstable field line, draws
its eigenfunction and, with ``scan=True``, the eigenvalue against field-line
label ``α`` and ballooning parameter ``ζ0`` on that surface.  In an
axisymmetric equilibrium ``λ`` does not depend on ``ζ0`` and ``α`` plays the
role of the ballooning angle ``θ_k`` (the angle where the radial wavenumber
vanishes), so the scan there is ``λ(α)`` alone.  The
eigenvalue is ``λ = (γ a_N / v_A)²``, positive when unstable.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from . import stability as stab

__all__ = ["run_ballooning", "BALLOONING_SURFACES"]

BALLOONING_SURFACES = tuple(np.round(np.linspace(0.1, 0.95, 18), 4))
_BLUE, _ORANGE = "#0072b2", "#d55e00"  # Okabe-Ito blue and vermillion


def run_ballooning(state: Any, runtime: Any, path: str | Path, *, scan: bool = False,
                   surfaces=BALLOONING_SURFACES, alphas=None, emit=print, **grid) -> dict:
    """Scan the surfaces, print a table, write ``path.png`` and ``path.npz``; return the arrays.

    The lines are the :func:`~vmex.core.stability.ballooning_lambda` defaults,
    eight ``α`` at ``ζ0 = 0``, unless ``alphas`` is given; ``grid`` takes its
    ``npoints``, ``nturns`` and ``radial_order``.  ``scan`` adds ``λ(α, ζ0)`` on the most
    unstable surface, 17 x 17 lines over a field period in ``ζ0``, or ``λ(α)``
    on 33 lines for an axisymmetric equilibrium.
    """
    t0 = time.perf_counter()
    axisym, lasym, nfp = int(runtime.resolution.ntor) == 0, bool(runtime.setup.lasym), int(runtime.resolution.nfp)

    def lines(n):  # stellarator symmetry maps alpha -> -alpha, so [0, pi] covers the lines unless lasym
        return np.linspace(0.0, 2.0 * np.pi, n, endpoint=False) if lasym else np.linspace(0.0, np.pi, n)

    alphas = lines(8) if alphas is None else np.atleast_1d(np.asarray(alphas, dtype=float))
    s = np.asarray(surfaces, dtype=float)
    emit(f" Infinite-n ideal ballooning: {len(s)} surfaces, {len(alphas)} field lines each at zeta0 = 0")
    lam = np.asarray(stab.ballooning_lambda(state, runtime, surfaces=s, alphas=alphas, **grid))[:, :, 0]
    profile, line = lam.max(axis=1), lam.argmax(axis=1)
    k = int(np.argmax(profile))
    s_top, alpha_top = float(s[k]), float(alphas[line[k]])
    eta, X, _ = stab.ballooning_eigenfunction(state, runtime, surface=s_top, alpha=alpha_top, **grid)
    out = dict(nfp=nfp, s=s, alpha=alphas, lambda_=lam, lambda_max=profile, s_top=s_top, alpha_top=alpha_top,
               eta=eta, X=X)
    if scan:
        zeta0 = np.array([0.0]) if axisym else np.linspace(-np.pi / nfp, np.pi / nfp, 17)
        scan_alpha = lines(33 if axisym else 17)
        emit(f"   scanning {len(scan_alpha)} field lines x {len(zeta0)} values of zeta0 at s = {s_top:.3f}")
        out.update(scan_alpha=scan_alpha, scan_zeta0=zeta0, scan_lambda=np.asarray(stab.ballooning_lambda(
            state, runtime, surfaces=[s_top], alphas=scan_alpha, zeta0s=zeta0, **grid))[0])
    emit(f" {'s':>6}  {'lambda_max':>11}  {'alpha':>6}  result")
    for j in range(len(s)):
        emit(f" {s[j]:>6.3f}  {profile[j]:>+11.3e}  {alphas[line[j]]:>6.3f}  "
             f"{'unstable' if profile[j] > 0 else 'stable'}")
    emit("   lambda = (growth rate * a_N / v_A)^2 with B_N = 2|psi_edge|/a_N^2; positive is unstable.")
    if not scan and not axisym:
        emit("   Lines at zeta0 = 0 only; --stability-ballooning scan varies alpha and zeta0 on the top surface.")
    path = Path(path)
    np.savez(path.with_suffix(".npz"), **{("lambda" if key == "lambda_" else key): v for key, v in out.items()})
    _plot(out, axisym, path.with_suffix(".png"))
    emit(f" Wrote ballooning figure and arrays: {path.with_suffix('.png')}, {path.with_suffix('.npz')} "
         f"({time.perf_counter() - t0:.1f} s)")
    return out


def _plot(out: dict, axisym: bool, path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    panels = 3 if "scan_lambda" in out else 2
    with plt.rc_context({"font.size": 10, "axes.titlesize": 10, "legend.fontsize": 8}):
        fig, axes = plt.subplots(1, panels, figsize=(3.5 * panels, 3.0), layout="constrained")
        ax = axes[0]
        s, profile = out["s"], out["lambda_max"]
        ax.axhspan(0.0, max(profile.max(), 0.0) * 1.15 + 1e-12, color=_ORANGE, alpha=0.08, lw=0)
        ax.axhline(0.0, color="k", lw=0.8, label="marginal, λ = 0")
        ax.plot(s, profile, "o-", color=_BLUE, ms=4, lw=1.4,
                label="max over α, ζ0 = 0")
        ax.plot([out["s_top"]], [profile.max()], "*", color=_ORANGE, ms=11, label="most unstable")
        ax.set(xlabel="normalized toroidal flux s", ylabel=r"$\lambda = (\gamma a_N / v_A)^2$",
               title="most unstable line per surface", xlim=(0, 1))
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax.legend(frameon=False)
        ax = axes[1]
        eta = out["eta"] / np.pi
        ax.plot(eta, out["X"], color=_BLUE, lw=1.4)
        ax.axhline(0.0, color="k", lw=0.6)
        # Show where the mode lives (|X| > 1e-3), at least two turns, not the whole line.
        live = np.abs(out["X"]) > 1e-3
        reach = max(1.1 * np.abs(eta[live]).max() if live.any() else 2.0, 2.0)
        ax.set_xlim(-min(reach, eta[-1]), min(reach, eta[-1]))
        ax.set(xlabel=r"$\eta = \theta^* - \alpha$  [$\pi$]", ylabel=r"$X / \max|X|$",
               title=f"eigenfunction, s = {out['s_top']:.2f}, α = {out['alpha_top']:.2f}")
        if panels == 3:
            ax = axes[2]
            lam = out["scan_lambda"]
            if axisym:  # zeta0 drops out; alpha is the ballooning angle theta_k
                ax.plot(out["scan_alpha"] / np.pi, lam[:, 0], "o-", color=_BLUE, ms=3, lw=1.4)
                ax.axhline(0.0, color="k", lw=0.8)
                low, high = min(lam.min(), 0.0), max(lam.max(), 0.0)
                pad = 0.1 * (high - low) or 1e-12   # keep 0 in view: lambda barely moves with theta_k
                ax.set(xlabel=r"ballooning angle $\theta_k = \alpha$  [$\pi$]", ylabel=r"$\lambda$",
                       ylim=(low - pad, high + pad))
                ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useOffset=False)
            else:
                top = max(np.abs(lam).max(), 1e-12)
                nfp = out["nfp"]
                mesh = ax.pcolormesh(out["scan_alpha"] / np.pi, out["scan_zeta0"] * nfp / np.pi, lam.T,
                                     shading="gouraud", cmap="RdBu_r", norm=TwoSlopeNorm(0.0, vmin=-top, vmax=top))
                if lam.min() < 0.0 < lam.max():
                    ax.contour(out["scan_alpha"] / np.pi, out["scan_zeta0"] * nfp / np.pi, lam.T, levels=[0.0],
                               colors="k", linewidths=0.8)
                fig.colorbar(mesh, ax=ax, label=r"$\lambda$")
                ax.set(xlabel=r"field line $\alpha$  [$\pi$]", ylabel=r"$\zeta_0$  [$\pi/N_{fp}$]")
            ax.set_title(f"λ on s = {out['s_top']:.2f}")
        for a in axes:
            a.spines[["top", "right"]].set_visible(False)
        fig.savefig(path, dpi=110, facecolor="white")
        plt.close(fig)
    return path
