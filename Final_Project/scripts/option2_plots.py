"""Figures for option 2 (reads results/option2/pilot_<encoding>.csv and
headroom_<encoding>.json; writes results/option2/*.png).

option2_encodings.png          supply loss vs r0 per encoding (4x4, packed,
                               128 rows per read; mean of 3 chips, bars = chip
                               min-max)
option2_latency_tradeoff.png   offset_digital: latency vs supply loss of every
                               (rows per read, placement, schedule), 4x4, chip 0,
                               fastest-for-its-loss configurations connected
option2_staggered.png          offset_digital: aligned (max overlap) vs
                               staggered bit planes, loss and layer-0 drop
                               (4x4, packed, mean of 3 chips)
option2_placement_topology.png offset_digital: packed vs spread, 4x4 vs 2x8
                               (max overlap, chip 0)
option2_headroom.png           floor and RMS static error vs mapping top s
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "option2")
ENCODINGS = ["offset_digital", "differential", "offset_unit"]
ENC_LABEL = {"offset_digital": "digital offset (main)", "differential": "differential (contrast)",
             "offset_unit": "unit column (control)"}

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3 (validated all-pairs)
# schedules: ordinal blue ramp by concurrency, staggered = orange + dashed
SCHED = {
    "sequential": ("sequential", "#86b6ef", "-"),
    "cap2": ("cap 2", "#5598e7", "-"),
    "cap4": ("cap 4", "#2a78d6", "-"),
    "max_overlap": ("max overlap (aligned)", "#104281", "-"),
    "staggered": ("staggered", "#eb6834", "--"),
}
R0 = [0.001, 0.003, 0.01, 0.03]
NOISE_PP = 0.35  # single-chip ADC-rounding noise (pilot check)


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def line(ax, x, y, color, ls="-", label=None, marker="o", **kw):
    ax.plot(x, y, color=color, linestyle=ls, linewidth=2, marker=marker, markersize=6,
            markeredgecolor=SURFACE, markeredgewidth=1.2, label=label, **kw)


def r0_axis(ax, drops=None):
    ax.set_xscale("log")
    ax.set_xticks(R0)
    if drops is None:
        ax.set_xticklabels([f"{r:g}" for r in R0])
    else:
        ax.set_xticklabels([f"{r:g}\n({d:.2f}%)" for r, d in zip(R0, drops)])
    ax.minorticks_off()
    ax.set_xlim(R0[0] / 1.4, R0[-1] * 1.4)


def end_label(ax, x, y, text, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center",
                fontsize=8.5, color=INK2)


def end_labels(ax, items, min_gap=0.055):
    """Right-end labels [(x, y, text)], pushed apart vertically so that
    neighbours are at least min_gap of the y range apart. Call after plotting."""
    lo, hi = ax.get_ylim()
    gap = min_gap * (hi - lo)
    items = sorted(items, key=lambda t: t[1])
    ys = [t[1] for t in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (x, y, text), y_lab in zip(items, ys):
        ax.annotate(text, (x, y), xytext=(x * 1.12, y_lab), textcoords="data", va="center",
                    fontsize=8.5, color=INK2)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=160, facecolor=SURFACE)
    plt.close(fig)


def fig_encodings(df):
    base = df[(df.topology == "4x4") & (df.placement == "packed") & (df.rows_per_read == 128)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True, facecolor=SURFACE)
    for ax, enc in zip(axes, ENCODINGS):
        style(ax)
        ax.axhspan(-NOISE_PP, NOISE_PP, color=GRID, alpha=0.6, linewidth=0)
        e = base[base.encoding == enc]
        for key in ["sequential", "max_overlap", "staggered"]:
            label, color, ls = SCHED[key]
            g = e[e.schedule == key].groupby("r0_ohm").supply_loss_search_pp
            m, lo, hi = g.mean(), g.min(), g.max()
            ax.errorbar(m.index, m.values, yerr=[m.values - lo.values, hi.values - m.values],
                        fmt="none", ecolor=color, elinewidth=1, capsize=0)
            line(ax, m.index, m.values, color, ls, label=label)
        drops = (e[e.schedule == "max_overlap"].groupby("r0_ohm").mean_drop_L0_pct.mean()
                 .reindex(R0).values)
        r0_axis(ax, drops)
        floor = e.drop_duplicates("chip_seed").floor_search_pp.mean()
        ax.set_title(f"{ENC_LABEL[enc]}   floor {floor:.2f} pp", color=INK, fontsize=10.5, loc="left")
        ax.set_xlabel("r0, Ω  (mean layer-0 drop, max overlap)", color=INK2, fontsize=9)
    axes[1].annotate("gray band: single-chip noise ±0.35 pp", (0.0009, NOISE_PP), xytext=(0, 5),
                     textcoords="offset points", fontsize=8, color=MUTED)
    axes[0].set_ylabel("supply loss = loss − floor (pp, search set)", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 0.92),
                   labelcolor=INK, title="schedule (mean of 3 chips; bar = chip range)",
                   title_fontsize=8.5)
    fig.suptitle("Only the digital-offset encoding loses accuracy when arrays share the supply  "
                 "(4×4, packed, 128 rows per read)", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "option2_encodings.png")


SHORT = {"sequential": "seq", "cap2": "cap 2", "cap4": "cap 4", "max_overlap": "max",
         "staggered": "stag"}


def pareto(d):
    d = d.sort_values(["latency_ns", "supply_loss_search_pp"])
    best, out = np.inf, []
    for _, r in d.iterrows():
        if r.supply_loss_search_pp < best - 1e-9:
            best = r.supply_loss_search_pp
            out.append(r)
    return pd.DataFrame(out)


def fig_tradeoff(df):
    d0 = df[(df.encoding == "offset_digital") & (df.chip_seed == 0) & (df.topology == "4x4")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), facecolor=SURFACE)
    rows_col = {128: CAT[0], 64: CAT[1], 32: CAT[2]}
    for ax, r0 in zip(axes, [0.01, 0.03]):
        style(ax)
        d = d0[d0.r0_ohm == r0]
        for rpr, color in rows_col.items():
            for pl, face in [("packed", SURFACE), ("spread", color)]:
                x = d[(d.rows_per_read == rpr) & (d.placement == pl)]
                ax.scatter(x.latency_ns, x.supply_loss_search_pp, s=46, facecolors=face,
                           edgecolors=color, linewidths=1.6, zorder=3,
                           label=f"{rpr} rows, {pl}" if r0 == 0.01 else None)
        f = pareto(d)
        ax.step(f.latency_ns, f.supply_loss_search_pp, where="post", color=INK2, linewidth=1,
                zorder=2)
        # number each front point below-left of it (that region is empty:
        # anything faster loses more) and list the numbers in a key
        key = []
        for i, (_, r) in enumerate(f.iterrows(), 1):
            ax.annotate(str(i), (r.latency_ns, r.supply_loss_search_pp), xytext=(-4, -4),
                        textcoords="offset points", ha="right", va="top", fontsize=8,
                        color=INK, fontweight="bold")
            key.append(f"{i}  {r.rows_per_read} rows · {r.placement} · {SCHED[r.schedule][0]}"
                       f"   {r.latency_ns:,.0f} ns, {r.supply_loss_search_pp:.2f} pp")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.05 * (hi - lo), hi)
        ax.text(0.30, 0.97, "fastest for its loss:\n" + "\n".join(key), transform=ax.transAxes,
                va="top", fontsize=7.5, color=INK2, linespacing=1.35)
        ax.set_xscale("log")
        ticks = [860, 1655, 3230, 6030, 11630]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:,}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("single-inference latency (ns)", color=INK2, fontsize=9)
        ax.set_title(f"r0 = {r0:g} Ω", color=INK, fontsize=11, loc="left")
    axes[0].set_ylabel("supply loss (pp, search set, chip 0)", color=INK2, fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8.5,
               loc="upper left", bbox_to_anchor=(0.005, 0.94), labelcolor=INK, ncol=6,
               title="filled = spread, open = packed", title_fontsize=8.5, alignment="left")
    fig.suptitle("Digital offset: the fastest configuration at each loss mixes rows per read, "
                 "concurrency cap, placement and bit order  (4×4, chip 0)",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    save(fig, "option2_latency_tradeoff.png")


def fig_staggered(df):
    d = df[(df.encoding == "offset_digital") & (df.topology == "4x4") & (df.placement == "packed")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), facecolor=SURFACE)
    ax = axes[0]
    style(ax)
    for rpr, mk in [(128, "o"), (64, "s"), (32, "^")]:
        for key in ["max_overlap", "staggered"]:
            label, color, ls = SCHED[key]
            m = d[(d.rows_per_read == rpr) & (d.schedule == key)].groupby("r0_ohm") \
                .supply_loss_search_pp.mean()
            line(ax, m.index, m.values, color, ls, label=label if rpr == 128 else None, marker=mk)
        end_label(ax, R0[-1], m.values[-1], f"{rpr} rows")
    r0_axis(ax)
    ax.set_xlim(R0[0] / 1.4, R0[-1] * 2.2)
    ax.set_xlabel("r0 (Ω)", color=INK2, fontsize=9)
    ax.set_ylabel("supply loss (pp, search set, mean of 3 chips)", color=INK2, fontsize=9)
    ax.set_title("Staggering bit planes cuts the loss ~20% at the same latency",
                 color=INK, fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)

    ax = axes[1]
    style(ax)
    e = d[d.rows_per_read == 128]
    for key in ["max_overlap", "staggered"]:
        label, color, ls = SCHED[key]
        m = e[e.schedule == key].groupby("r0_ohm").mean_drop_L0_msb_pct.mean()
        line(ax, m.index, m.values, color, ls, label=f"MSB plane, {label}")
    m = e[e.schedule == "max_overlap"].groupby("r0_ohm").mean_drop_L0_pct.mean()
    line(ax, m.index, m.values, MUTED, ":", label="all planes (same for both)", marker="D")
    r0_axis(ax)
    ax.set_xlabel("r0 (Ω)", color=INK2, fontsize=9)
    ax.set_ylabel("mean layer-0 rail drop (%)", color=INK2, fontsize=9)
    ax.set_title("Why: MSB planes stop coinciding  (128 rows)",
                 color=INK, fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    fig.suptitle("Digital offset: aligned vs staggered bit planes  (4×4, packed)",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "option2_staggered.png")


def fig_placement(df):
    d = df[(df.encoding == "offset_digital") & (df.chip_seed == 0) & (df.schedule == "max_overlap")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True, facecolor=SURFACE)
    topo_col = {"4x4": CAT[0], "2x8": CAT[2]}
    labels = {}
    for ax, rpr in zip(axes, [128, 64]):
        style(ax)
        labels[ax] = []
        for topo, color in topo_col.items():
            for pl, ls, mk in [("packed", "-", "o"), ("spread", "--", "s")]:
                x = d[(d.rows_per_read == rpr) & (d.topology == topo) & (d.placement == pl)] \
                    .sort_values("r0_ohm")
                line(ax, x.r0_ohm, x.supply_loss_search_pp, color, ls, marker=mk,
                     label=f"{topo}, {pl}")
                labels[ax].append((R0[-1], x.supply_loss_search_pp.values[-1], f"{topo} {pl}"))
        r0_axis(ax)
        ax.set_xlim(R0[0] / 1.4, R0[-1] * 2.6)
        ax.set_xlabel("r0 (Ω)", color=INK2, fontsize=9)
        ax.set_title(f"{rpr} rows per read", color=INK, fontsize=11, loc="left")
    axes[0].set_ylabel("supply loss (pp, search set, chip 0)", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK,
                   title="topology, placement", title_fontsize=8.5)
    fig.suptitle("Digital offset, max overlap: spreading blocks over branches helps; "
                 "8 arrays per branch (2×8) hurts", color=INK, fontsize=12, x=0.01, ha="left")
    for ax, items in labels.items():  # shared y: limits are final now
        end_labels(ax, items)
    fig.tight_layout()
    save(fig, "option2_placement_topology.png")


def fig_headroom():
    H = {e: json.load(open(os.path.join(OUT, f"headroom_{e}.json"))) for e in ENCODINGS}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), facecolor=SURFACE)
    for (ax, key, ylabel) in [(axes[0], "floor", "floor: loss with no supply drop (pp, search set)"),
                              (axes[1], "rms_err", "RMS static error of M_eff (weight units)")]:
        style(ax)
        for enc, color in zip(ENCODINGS, CAT):
            rows = H[enc]["rows"]
            s = np.array([r["s"] for r in rows])
            if key == "floor":
                y = np.array([r["floor_mean_pp"] for r in rows])
                for r in rows:
                    ax.scatter([r["s"]] * len(r["floor_search_pp"]), r["floor_search_pp"], s=14,
                               color=color, alpha=0.35, linewidths=0, zorder=2)
            else:
                y = np.array([r["rms_err"] for r in rows])
            line(ax, s, y, color, label=ENC_LABEL[enc])
            pick = H[enc]["s_by_static_error"]
            j = int(np.argmin(np.abs(s - pick)))
            ax.scatter([s[j]], [y[j]], s=150, facecolors="none", edgecolors=INK, linewidths=1.2,
                       zorder=4)
        rows = H["offset_digital"]["rows"]
        ax.set_xticks([r["s"] for r in rows])
        ax.set_xticklabels([f"{r['s']:.1f}\n{r['g_top_uS']:.1f} µS\n{100 * r['clipped_frac']:.1f}%"
                            for r in rows])
        ax.set_xlabel("mapping top s  /  g_top  /  cells clipped (digital offset)",
                      color=INK2, fontsize=9)
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    axes[0].axhline(3.0, color=MUTED, linewidth=1, linestyle="--")
    axes[0].annotate("3 pp limit", (1.0, 3.0), xytext=(6, -10), textcoords="offset points",
                     ha="right", fontsize=8, color=MUTED)
    axes[1].text(0.8, 0.67, "digital offset and unit column coincide\n(same weight cells; the unit "
                 "column\nadds one zero column per array)", ha="center", va="center", fontsize=8,
                 color=INK2)
    axes[0].set_title("Floor: dots = chips, line = mean, ring = chosen s",
                      color=INK, fontsize=10.5, loc="left")
    axes[1].set_title("Selection rule: smallest RMS static error (label-free)",
                      color=INK, fontsize=10.5, loc="left")
    axes[0].legend(frameon=False, fontsize=9, loc="upper center", labelcolor=INK)
    fig.suptitle("Headroom for IR-drop pre-distortion: s = 0.9 for the offset encodings, "
                 "1.0 for differential", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "option2_headroom.png")


def main():
    df = pd.concat([pd.read_csv(os.path.join(OUT, f"pilot_{e}.csv")) for e in ENCODINGS],
                   ignore_index=True)
    fig_encodings(df)
    fig_tradeoff(df)
    fig_staggered(df)
    fig_placement(df)
    fig_headroom()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
