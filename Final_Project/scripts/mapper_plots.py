"""Figures and summary tables for the mapper comparison (plan Step 7).

Reads
  results/mapper/compare.csv                    main run: worst of search chips
                                                0-2, held-out chips 3-4, 5000/5000
                                                images, 128 rows per array
  results/mapper/with_array_splits/compare.csv  the same, full only, with
                                                across-array splits allowed
  results/mapper/earlier/single_chip_margin/    first sweep: search on chip 0,
                                                2000/8000 images, splits allowed
  results/mapper/earlier/worst_of_3_2000img/    second sweep: worst of chips
                                                0-2, 2000/8000 images, top 8
                                                placements, splits allowed
Writes results/mapper/*.png and prints the tables used in the README.

mapper_latency.png   offset_digital, main run: latency vs r0 for each method,
                     one panel per topology (columns) and budget (rows);
                     x = infeasible
mapper_transfer.png  offset_digital, full, runs that need more than max
                     overlap: worst test-set loss on chips the search never
                     saw, relative to the budget
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "mapper")
MAIN = os.path.join(OUT, "compare.csv")
SPLIT = os.path.join(OUT, "with_array_splits", "compare.csv")
SINGLE = os.path.join(OUT, "earlier", "single_chip_margin", "compare.csv")
WORST3_2000 = os.path.join(OUT, "earlier", "worst_of_3_2000img", "compare.csv")

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3 (validated all-pairs, scripts/option2_plots.py)
METHODS = [("cap_sweep", "cap sweep (baseline)", CAT[0]), ("serialize_only", "serialize only (baseline)", CAT[1]),
           ("full", "full mapper", CAT[2])]
TOPOS = [("4x4", "4x4 (shared trunk)"), ("2x8", "2x8 (shared trunk)"),
         ("4x4_independent", "4 independent branches"), ("16_supplies", "16 independent supplies")]
R0 = [0.001, 0.003, 0.01, 0.03, 0.1]
BUDGETS = [0.5, 1.0, 2.0]
MAX_OVERLAP_NS = 860.0
KEY = ["encoding", "topology", "r0_ohm", "budget_pp"]


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_latency(df):
    od = df[df.encoding == "offset_digital"]
    top = 1.08 * od.latency_ns.max()
    fig, axes = plt.subplots(len(BUDGETS), len(TOPOS), figsize=(13, 8.2), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for i, b in enumerate(BUDGETS):
        for j, (t, tlabel) in enumerate(TOPOS):
            ax = axes[i, j]
            style(ax)
            g = od[(od.topology == t) & (od.budget_pp == b)]
            for k, (m, label, c) in enumerate(METHODS):
                gm = g[g.method == m].sort_values("r0_ohm")
                ok = gm[gm.feasible == 1]
                ax.plot(ok.r0_ohm, ok.latency_ns, color=c, linewidth=2, marker="o", markersize=6,
                        markeredgecolor=SURFACE, markeredgewidth=1.2, label=label, zorder=3 + k)
                bad = gm[gm.feasible == 0]
                ax.scatter(bad.r0_ohm * (1 + 0.12 * (k - 1)), np.full(len(bad), top), marker="x", s=36,
                           color=c, linewidths=2, zorder=3 + k, clip_on=False)
            ax.axhline(MAX_OVERLAP_NS, color=MUTED, linewidth=1, linestyle=":", zorder=1)
            ax.set_xscale("log")
            ax.set_xticks(R0)
            ax.set_xticklabels([f"{r:g}" for r in R0])
            ax.minorticks_off()
            ax.set_xlim(R0[0] / 1.5, R0[-1] * 1.5)
            ax.set_ylim(0, top * 1.04)
            if i == 0:
                ax.set_title(tlabel, fontsize=10, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(f"budget {b:g} pp\nlatency (ns)", fontsize=9, color=INK2)
            if i == len(BUDGETS) - 1:
                ax.set_xlabel("feed resistance r0 (Ω)", fontsize=9, color=INK2)
    h, lab = axes[0, 0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=INK2, marker="x", linestyle="none", markersize=6, markeredgewidth=2),
          plt.Line2D([], [], color=MUTED, linestyle=":", linewidth=1)]
    lab += ["infeasible (no mapping meets the budget)", f"max overlap ({MAX_OVERLAP_NS:.0f} ns)"]
    fig.legend(h, lab, loc="upper center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Digital-offset encoding: single-inference latency at a supply-loss budget "
                 "(worst of search chips 0–2, 128 rows per array)", fontsize=11, color=INK, y=1.035)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = os.path.join(OUT, "mapper_latency.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("wrote", path)


def needs_more(df, single_chip=False):
    """Feasible runs of `full` (offset_digital) that need more than max overlap,
    with `unseen` = the worst test-set loss on chips the search never saw."""
    g = df[(df.encoding == "offset_digital") & (df.method == "full") & (df.feasible == 1)
           & (df.latency_ns > MAX_OVERLAP_NS)].copy()
    if single_chip:
        g = g[g.margin_pp == 0]
        g["unseen"] = g[["supply_loss_test_chip1_pp", "supply_loss_test_chip2_pp"]].max(axis=1)
    else:
        g["unseen"] = g.test_worst_heldout_pp
    return g


def transfer_groups(single, split, main):
    return [("search on chip 0\n2000 images, splits allowed\nunseen chips 1, 2", needs_more(single, True), CAT[0]),
            ("worst of chips 0–2\n5000 images, splits allowed\nunseen chips 3, 4", needs_more(split), CAT[1]),
            ("worst of chips 0–2\n5000 images, 128 rows per array\nunseen chips 3, 4", needs_more(main), CAT[2])]


def fig_transfer(single, split, main):
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    rng = np.random.default_rng(0)
    groups = transfer_groups(single, split, main)
    ticks = []
    for x, (label, g, c) in enumerate(groups):
        r = (g.unseen / g.budget_pp).to_numpy()
        jit = x + rng.uniform(-0.18, 0.18, len(r))
        across = (g.rows_per_array < 128).to_numpy()
        ax.scatter(jit[~across], r[~across], s=30, color=c, edgecolor=SURFACE, linewidth=1, zorder=3)
        ax.scatter(jit[across], r[across], s=34, marker="D", facecolor=SURFACE, edgecolor=c, linewidth=1.6, zorder=3)
        ticks.append(f"{label}\n{100 * np.mean(r > 1.0):.0f}% of {len(r)} runs over budget")
    ax.scatter([], [], s=30, color=INK2, label="128 rows per array (unsplit or split over time)")
    ax.scatter([], [], s=34, marker="D", facecolor=SURFACE, edgecolor=INK2, linewidth=1.6,
               label="64 rows per array (split across arrays)")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.axhline(1.0, color=INK2, linewidth=1.2, linestyle="--", zorder=2)
    ax.annotate("budget", (len(groups) - 0.5, 1.0), xytext=(0, 4), textcoords="offset points", ha="right",
                fontsize=8.5, color=INK2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(ticks, fontsize=8.5, color=INK)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylabel("worst unseen-chip test loss / budget", fontsize=9, color=INK2)
    ax.set_title("Does the budget hold on chips the search never saw?\n"
                 "digital offset, full mapper, runs that need more than max overlap",
                 fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    path = os.path.join(OUT, "mapper_transfer.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("wrote", path)


def latency_wide(df):
    d = df.copy()
    d["lat"] = d.latency_ns.where(d.feasible == 1)
    w = d.pivot_table(index=KEY, columns="method", values="lat", aggfunc="first")
    return w.reindex(d[KEY].drop_duplicates().set_index(KEY).index)


def tables(single, worst3_2000, split, main):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    df = main
    w = latency_wide(df)[[m for m, _, _ in METHODS]]
    f = df[df.method == "full"].set_index(KEY)
    w["full_rows"] = f.apply(lambda r: f"({r.rows_per_array:.0f},{r.rows_per_read:.0f})" if r.feasible else "-", axis=1)
    w["search_worst"] = f.supply_loss_search_pp
    w["test_search_chips"] = f.test_worst_search_chips_pp
    w["test_heldout"] = f.test_worst_heldout_pp
    w["n_sim"] = f.n_sim
    print("\n=== main run: latency (ns) per method, full's row setting and losses (pp) ===")
    print(w.round(2).to_string())

    print("\n=== main run: feasibility and speed-up per encoding ===")
    for enc, g in w.groupby(level=0):
        feas = {m: int(g[m].notna().sum()) for m, _, _ in METHODS}
        both_s = g[g.full.notna() & g.serialize_only.notna() & (g.serialize_only > MAX_OVERLAP_NS)]
        both_c = g[g.full.notna() & g.cap_sweep.notna() & (g.cap_sweep > MAX_OVERLAP_NS)]
        slower = int(((g.full > g.serialize_only + 1e-6) | (g.full > g.cap_sweep + 1e-6)).sum())
        print(f"{enc}: {len(g)} cases, feasible {feas}, full at max overlap {int((g.full == MAX_OVERLAP_NS).sum())}, "
              f"only full feasible {int((g.full.notna() & g.serialize_only.isna() & g.cap_sweep.isna()).sum())}, "
              f"full slower than a baseline {slower}")
        if len(both_s):
            r = both_s.full / both_s.serialize_only
            print(f"   full / serialize_only where the latter > max overlap: median {r.median():.2f}, "
                  f"min {r.min():.2f}, max {r.max():.2f} (n={len(r)})")
        if len(both_c):
            r = both_c.full / both_c.cap_sweep
            print(f"   full / cap_sweep where the latter > max overlap: median {r.median():.2f}, "
                  f"min {r.min():.2f}, max {r.max():.2f} (n={len(r)})")
    print("\n=== main run: full's row settings ===")
    print(df[(df.method == "full") & (df.feasible == 1)].groupby(["encoding", "rows_per_array", "rows_per_read"])
          .size().to_string())
    print("\n=== main run: budget on the test set (feasible runs; search chips / held-out chips) ===")
    fe = df[df.feasible == 1]
    print(fe.groupby(["encoding", "method"])[["meets_budget_test_search_chips", "meets_budget_test_heldout"]]
          .mean().round(2).to_string())
    print("\n=== transfer (offset_digital, full, > max overlap): share over budget on unseen chips ===")
    for label, g, _ in transfer_groups(single, split, main):
        print(f"{label.replace(chr(10), ' | ')}: {np.mean(g.unseen > g.budget_pp):.2f} of {len(g)}; "
              f"splits across arrays {int((g.rows_per_array < 128).sum())} "
              f"(over budget {int(((g.rows_per_array < 128) & (g.unseen > g.budget_pp)).sum())})")

    sp = split.set_index(KEY)
    fm = f
    c = pd.DataFrame({"full_128": fm.latency_ns.where(fm.feasible == 1),
                      "with_splits": sp.latency_ns.where(sp.feasible == 1),
                      "rows_with_splits": sp.apply(lambda r: f"({r.rows_per_array:.0f},{r.rows_per_read:.0f})"
                                                   if r.feasible else "-", axis=1),
                      "split_heldout": sp.test_worst_heldout_pp, "split_floor": sp.split_floor_pp})
    c = c[(c.rows_with_splits.str.startswith("(64")) | (c.rows_with_splits.str.startswith("(32"))
          | (c.full_128.isna() != c.with_splits.isna())]
    print("\n=== with across-array splits allowed (full): where it changes the answer ===")
    print(c.round(2).to_string())

    k = ["topology", "r0_ohm", "budget_pp"]
    sel = lambda d, col: d[(d.encoding == "offset_digital") & (d.method == "full")].set_index(k).latency_ns.where(
        d[(d.encoding == "offset_digital") & (d.method == "full")].set_index(k).feasible == 1).rename(col)
    s1 = single[single.margin_pp == 0]
    h = pd.concat([sel(s1, "chip0_2000"), sel(worst3_2000, "worst3_2000_splits"),
                   sel(split, "worst3_5000_splits"), sel(main, "worst3_5000_128")], axis=1)
    h = h[(h > MAX_OVERLAP_NS).any(axis=1) | h.isna().any(axis=1)]
    print("\n=== full latency (ns) across the runs (offset_digital; NaN = infeasible) ===")
    print(h.to_string())
    print("\n=== search effort (n_sim = mappings, each on 3 chips; search_s = wall time) ===")
    print(df.groupby(["encoding", "method"])[["n_sim", "search_s"]].agg(["mean", "max"]).round(1).to_string())
    print("--- earlier run (2000 search images, top-8 placements, splits allowed) ---")
    print(worst3_2000.groupby(["encoding", "method"])[["n_sim", "search_s"]].agg(["mean", "max"]).round(1).to_string())


def main():
    main_df, split = pd.read_csv(MAIN), pd.read_csv(SPLIT)
    single, worst3_2000 = pd.read_csv(SINGLE), pd.read_csv(WORST3_2000)
    fig_latency(main_df)
    fig_transfer(single, split, main_df)
    tables(single, worst3_2000, split, main_df)


if __name__ == "__main__":
    main()
