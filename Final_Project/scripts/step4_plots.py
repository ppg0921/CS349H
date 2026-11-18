"""Figures for the pilot (reads results/step4/pilot.csv).

pilot_loss_vs_r0.png        search-set accuracy loss vs. supply resistance, one
                            line per schedule (ordinal: more concurrency = darker),
                            faceted by placement (two-branch topology, chip seed 0)
pilot_overlap_penalty.png   max-overlap minus sequential loss per chip seed, with
                            paired standard errors
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "step4")

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ORDINAL = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]  # blue 250..650
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a"]
MARKERS = ["o", "s", "^"]
SCHEDULES = [("sequential", "sequential"), ("cap2", "cap 2"), ("cap4", "cap 4"),
             ("cap7", "cap 7"), ("max_overlap", "max overlap")]


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def r0_ticks(ax, df):
    sub = df[(df.schedule == "max_overlap") & (df.alpha_mode == "actual") & (df.chip_seed == 0)
             & (df.placement == "fill") & (df.topology == "two_branch")].sort_values("r0_ohm")
    ax.set_xscale("log")
    ax.set_xticks(sub.r0_ohm)
    ax.set_xticklabels([f"{r:g} Ω\n({d:.1f}%)" for r, d in zip(sub.r0_ohm, sub.max_slot_mean_drop_pct)])
    ax.minorticks_off()


def fig_loss(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, facecolor=SURFACE)
    base = df[(df.topology == "two_branch") & (df.chip_seed == 0) & (df.alpha_mode == "actual")]
    for ax, pl in zip(axes, ["fill", "alternate"]):
        style(ax)
        for (key, label), color in zip(SCHEDULES, ORDINAL):
            s = base[(base.placement == pl) & (base.schedule == key)].sort_values("r0_ohm")
            ax.plot(s.r0_ohm, s.loss_search_pp, color=color, linewidth=2, marker="o",
                    markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5, label=label)
        r0_ticks(ax, df)
        title = {"fill": "Fill one branch (blocks on taps 0–14)",
                 "alternate": "Alternate branches"}[pl]
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("trunk/branch segment r0  (worst slot mean drop, fill + max overlap)",
                      color=INK2, fontsize=9)
    axes[0].set_ylabel("accuracy loss vs. A_SW (pp, search set)", color=INK2, fontsize=9)
    axes[1].legend(title="schedule", frameon=False, fontsize=9, title_fontsize=9, loc="upper left",
                   labelcolor=INK)
    fig.suptitle("Accuracy loss stays flat until the rail drop reaches ~10%",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pilot_loss_vs_r0.png"), dpi=160, facecolor=SURFACE)


def fig_penalty(df):
    fig, ax = plt.subplots(figsize=(6.4, 4.2), facecolor=SURFACE)
    style(ax)
    base = df[(df.topology == "two_branch") & (df.placement == "fill") & (df.alpha_mode == "actual")]
    ax.axhline(0, color=INK2, linewidth=1)
    for seed, color, mk in zip(sorted(base.chip_seed.unique()), CATEGORICAL, MARKERS):
        seq = base[(base.chip_seed == seed) & (base.schedule == "sequential")].sort_values("r0_ohm")
        mx = base[(base.chip_seed == seed) & (base.schedule == "max_overlap")].sort_values("r0_ohm")
        pen = mx.loss_search_pp.values - seq.loss_search_pp.values
        x = mx.r0_ohm.values * (1 + 0.06 * (seed - 1))  # small horizontal dodge
        ax.errorbar(x, pen, yerr=mx.paired_se_pp.values, color=color, linewidth=2, marker=mk,
                    markersize=7, markeredgecolor=SURFACE, capsize=3, label=f"chip seed {seed}")
    r0_ticks(ax, df)
    ax.set_ylabel("max-overlap loss − sequential loss (pp)", color=INK2, fontsize=9)
    ax.set_xlabel("r0  (worst slot mean drop)", color=INK2, fontsize=9)
    ax.set_title("Overlap penalty per programming-error draw (±1 paired SE)",
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pilot_overlap_penalty.png"), dpi=160, facecolor=SURFACE)


def main():
    df = pd.read_csv(os.path.join(OUT, "pilot.csv"))
    fig_loss(df)
    fig_penalty(df)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
