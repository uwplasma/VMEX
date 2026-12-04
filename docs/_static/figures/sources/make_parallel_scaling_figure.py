#!/usr/bin/env python3
"""Draw ``readme_parallel_scaling.webp`` from ``benchmarks/parallel_scaling.json``.

Panels: a 16-member scan on one GPU and spread over the four GPUs of a node,
one solve's warm time against the number of Fourier modes on a datacenter GPU
and its host CPU, and one least-squares Jacobian, exact on the GPU and the
CPU against finite differences on CPU threads.  Each bar or point is the
fastest of the recorded rounds.

    python docs/_static/figures/sources/make_parallel_scaling_figure.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[4]
DATA = json.loads((REPO / "benchmarks" / "parallel_scaling.json").read_text())
OUT = REPO / "docs" / "_static" / "figures" / "readme_parallel_scaling.webp"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COLORS = {"GPU": "#4a3aa7", "CPU": "#e34948"}
matplotlib.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "text.color": INK,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "axes.linewidth": 0.8,
    "grid.color": GRID, "xtick.color": MUTED, "ytick.color": INK2, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.labelsize": 9, "legend.frameon": False, "legend.fontsize": 7.5,
    "axes.titlesize": 9.5, "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True})


def bars(ax, panel, xlabel, log=False):
    rows = panel["rows"]
    best = [min(row["runs"]) for row in rows]
    ax.barh([row["label"] for row in rows], best, color=[COLORS[row["device"]] for row in rows])
    for k, value in enumerate(best):
        ax.text(value, k, f" {value:.1f} s", va="center", fontsize=7.5, color=INK2)
    ax.invert_yaxis()
    ax.set(xscale="log" if log else "linear", xlabel=xlabel, title=panel["case"])
    ax.grid(axis="y", visible=False)


fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), dpi=110)
bars(axes[0], DATA["one_node_ensemble"], "wall time [s]")
solve = DATA["single_solve"]
for device in ("GPU", "CPU"):
    rows = [row for row in solve["rows"] if row["device"] == device]
    axes[1].plot([row["mnmax"] for row in rows], [min(row["runs"]) for row in rows], "o-", ms=3.5,
                 color=COLORS[device], label=solve["labels"][device])
axes[1].set(xscale="log", yscale="log", xlabel="Fourier modes (mnmax)", ylabel="warm solve [s]",
            title=solve["case"])
axes[1].legend(loc="upper left")
bars(axes[2], DATA["jacobian"], "one residual + Jacobian, warm [s]", log=True)
fig.tight_layout()
fig.savefig(OUT, dpi=110, pil_kwargs={"lossless": False, "quality": 85, "method": 6})
print("wrote", OUT)
