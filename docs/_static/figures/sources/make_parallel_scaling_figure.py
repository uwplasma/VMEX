#!/usr/bin/env python3
"""Draw ``readme_parallel_scaling.webp`` from the measured times below.

Panels: a 16-member scan on one GPU and spread over the four GPUs of a node,
one solve's warm time against the number of Fourier modes on a datacenter GPU
and its host CPU, and one least-squares Jacobian, exact on the GPU and the
CPU against finite differences on CPU threads.  Each bar or point is the
fastest of the recorded rounds.

Measured on HPC nodes, NVIDIA JAX container (JAX 0.11.2), float64, warm
(compile cache filled).  Ensemble: one node with 4 A100 80 GB; single solve
and Jacobian: one A100 40 GB and 16 threads of its 64-core host CPU (32 for
finite differences).  ``runs`` lists every alternated round.

    python docs/_static/figures/sources/make_parallel_scaling_figure.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[4]
DATA = {
    "one_node_ensemble": {"case": "16 QA members (ns 16/51/101, mpol = ntor = 8), one node", "rows": [
        {"label": '1 GPU (device="gpu")', "device": "GPU", "runs": [48.38, 48.74]},
        {"label": "4 GPUs, default", "device": "GPU", "runs": [16.43, 16.54]}]},
    "single_solve": {"case": "One QA solve, ns = 51", "labels": {"GPU": "A100", "CPU": "16 host threads"}, "rows": [
        {"device": device, "mnmax": mnmax, "runs": runs} for mnmax, device, runs in (
            (18, "GPU", [1.03, 1.03]), (18, "CPU", [0.96, 0.89]), (32, "GPU", [1.3, 1.32]),
            (32, "CPU", [1.26, 1.26]), (50, "GPU", [1.23, 1.23]), (50, "CPU", [1.86, 1.76]),
            (1152, "GPU", [1.66, 1.63]), (1152, "CPU", [14.94, 15.07]))]},
    "jacobian": {"case": "QA least squares, 24 coefficients", "rows": [
        {"label": "exact, A100", "device": "GPU", "runs": [1.683, 0.681, 0.635]},
        {"label": "exact, 16 host threads", "device": "CPU", "runs": [4.516, 3.982, 3.982]},
        {"label": "finite differences, 32 threads", "device": "CPU", "runs": [36.064, 35.9, 35.659]}]},
}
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
