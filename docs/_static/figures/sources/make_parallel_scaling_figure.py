#!/usr/bin/env python3
"""Draw ``readme_parallel_scaling.webp`` from ``benchmarks/parallel_scaling.json``.

Panels: weak and strong scaling of a task-farmed scan (one process per GPU,
1-4 nodes), one solve's warm time and peak memory against the number of
Fourier modes on a datacenter GPU, a workstation GPU and their host CPUs, and
one exact least-squares Jacobian against finite differences.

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
COLORS = {"datacenter GPU": "#4a3aa7", "workstation GPU": "#2a78d6",
          "datacenter host CPU": "#e34948", "workstation host CPU": "#eb9a3a"}
matplotlib.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "text.color": INK,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "axes.linewidth": 0.8,
    "grid.color": GRID, "xtick.color": MUTED, "ytick.color": INK2, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.labelsize": 9, "legend.frameon": False, "legend.fontsize": 7.5,
    "axes.titlesize": 9.5, "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True})

fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2), dpi=110)
farm = DATA["task_farm"]
gpus = [row["gpus"] for row in farm["weak"]]

ax = axes[0, 0]
ax.plot(gpus, [row["wall_s"] for row in farm["weak"]], "o-", color=COLORS["datacenter GPU"],
        label=f"{farm['members_per_gpu']} members per GPU")
ax.axhline(farm["weak"][0]["wall_s"], color=MUTED, lw=0.8, ls=":", label="ideal")
ax.set(xticks=gpus, xlabel="GPUs (4 per node)", ylabel="wall time [s]", ylim=(0, None),
       title="Weak scaling, task farm")
ax.legend()

ax = axes[0, 1]
strong = farm["strong"]
ax.plot(gpus, [row["wall_s"] for row in strong], "o-", color=COLORS["datacenter GPU"],
        label=f"{farm['members_strong']} members")
ax.plot(gpus, [strong[0]["wall_s"] * gpus[0] / g for g in gpus], color=MUTED, lw=0.8, ls=":",
        label="ideal")
ax.set(xticks=gpus, xlabel="GPUs (4 per node)", ylabel="wall time [s]", ylim=(0, None),
       title="Strong scaling, task farm")
ax.legend()

ax = axes[0, 2]
node = DATA["one_node_ensemble"]
labels = [row["label"] for row in node]
ax.barh(labels, [row["wall_s"] for row in node], color=[COLORS["datacenter GPU"]] * len(node))
for k, row in enumerate(node):
    ax.text(row["wall_s"], k, f" {row['wall_s']:.0f} s", va="center", fontsize=7.5, color=INK2)
ax.invert_yaxis()
ax.set(xlabel="wall time [s]", title=f"{node[0]['members']} members, one node, one process")
ax.grid(axis="y", visible=False)

for ax, key, ylabel, title in ((axes[1, 0], "warm_s", "warm solve [s]", "One solve against resolution"),
                               (axes[1, 1], "peak_MiB", "peak memory [MiB]", "Peak memory of one solve")):
    for name, rows in DATA["single_solve"]["series"].items():
        rows = [r for r in rows if r.get(key) is not None]
        ax.plot([r["mnmax"] for r in rows], [r[key] for r in rows], "o-", ms=3.5,
                color=COLORS[name], label=name)
    ax.set(xscale="log", yscale="log", xlabel="Fourier modes (mnmax)", ylabel=ylabel, title=title)
axes[1, 0].legend(loc="upper left")
axes[1, 0].set_title(f"One solve: {DATA['single_solve']['case']}")
axes[1, 1].text(0.98, 0.15, DATA["single_solve"]["memory_note"].replace("; ", "\n"),
                transform=axes[1, 1].transAxes, ha="right", va="center", fontsize=7.5, color=MUTED)

ax = axes[1, 2]
jac = DATA["jacobian"]
labels = [row["label"] for row in jac["rows"]]
ax.barh(labels, [row["warm_s"] for row in jac["rows"]],
        color=[COLORS[row["device"]] for row in jac["rows"]])
for k, row in enumerate(jac["rows"]):
    ax.text(row["warm_s"], k, f" {row['warm_s']:.1f} s", va="center", fontsize=7.5, color=INK2)
ax.invert_yaxis()
ax.set(xscale="log", xlabel="one residual + Jacobian, warm [s]", title=jac["title"])
ax.grid(axis="y", visible=False)

fig.tight_layout()
fig.savefig(OUT, dpi=110, pil_kwargs={"lossless": False, "quality": 85, "method": 6})
print("wrote", OUT)
