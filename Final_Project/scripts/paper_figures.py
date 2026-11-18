"""Compact figure for the report (main.tex): the mapper_latency.png grid
(digital offset, main run) sized for one ACM acmsmall text width.

Usage: python scripts/paper_figures.py   -> results/mapper/paper_latency.png (300 dpi)
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mapper_plots import BUDGETS, INK, INK2, MAIN, MAX_OVERLAP_NS, METHODS, MUTED, OUT, R0  # noqa: E402

GRID = "#e6e5df"
TOPOS = [("4x4", "4x4, shared trunk"), ("2x8", "2x8, shared trunk"),
         ("4x4_independent", "4 independent branches"), ("16_supplies", "16 independent supplies")]


def main():
    od = pd.read_csv(MAIN)
    od = od[od.encoding == "offset_digital"]
    top = 1.08 * od.latency_ns.max() / 1000
    fig, axes = plt.subplots(len(BUDGETS), len(TOPOS), figsize=(5.4, 2.8), sharex=True, sharey=True)
    for i, b in enumerate(BUDGETS):
        for j, (t, tlabel) in enumerate(TOPOS):
            ax = axes[i, j]
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#b9b8ae")
                ax.spines[side].set_linewidth(0.6)
            ax.tick_params(colors=INK2, labelsize=6, length=2, width=0.5, pad=1.5)
            ax.grid(True, color=GRID, linewidth=0.5)
            ax.set_axisbelow(True)
            g = od[(od.topology == t) & (od.budget_pp == b)]
            for k, (m, label, c) in enumerate(METHODS):
                gm = g[g.method == m].sort_values("r0_ohm")
                ok = gm[gm.feasible == 1]
                ax.plot(ok.r0_ohm, ok.latency_ns / 1000, color=c, linewidth=1.2, marker="o", markersize=3,
                        markeredgecolor="white", markeredgewidth=0.5, label=label, zorder=3 + k)
                bad = gm[gm.feasible == 0]
                ax.scatter(bad.r0_ohm * (1 + 0.14 * (k - 1)), np.full(len(bad), top), marker="x", s=10,
                           color=c, linewidths=1.0, zorder=3 + k, clip_on=False)
            ax.axhline(MAX_OVERLAP_NS / 1000, color=MUTED, linewidth=0.7, linestyle=":", zorder=1)
            ax.set_xscale("log")
            ax.set_xticks(R0)
            ax.set_xticklabels([f"{1000 * r:g}" for r in R0])
            ax.minorticks_off()
            ax.set_xlim(R0[0] / 1.5, R0[-1] * 1.5)
            ax.set_ylim(0, top * 1.04)
            if i == 0:
                ax.set_title(tlabel, fontsize=6.5, color=INK, loc="left", pad=3)
            if j == 0:
                ax.set_ylabel(f"budget {b:g} pp\nlatency (µs)", fontsize=6.5, color=INK2, labelpad=2)
            if i == len(BUDGETS) - 1:
                ax.set_xlabel("feed resistance $r_0$ (mΩ)", fontsize=6.5, color=INK2, labelpad=1.5)
    h, lab = axes[0, 0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=INK2, marker="x", linestyle="none", markersize=3.5, markeredgewidth=1),
          plt.Line2D([], [], color=MUTED, linestyle=":", linewidth=0.8)]
    lab += ["infeasible", f"max overlap ({MAX_OVERLAP_NS:.0f} ns)"]
    fig.legend(h, lab, loc="upper center", ncol=5, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, 1.02),
               handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.95), pad=0.3, h_pad=0.4, w_pad=0.4)
    path = os.path.join(OUT, "paper_latency.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()
