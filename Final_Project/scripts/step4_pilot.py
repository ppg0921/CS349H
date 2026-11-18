"""Pilot: how much accuracy changes between sequential and maximum legal overlap.

Sweeps supply resistance for two topologies and two placements, comparing the
sequential schedule, concurrency caps, and maximum overlap (earliest-legal).
A diagnostic run replaces each image's alpha by its mean over the layer's
reads ('layer_mean'): same average drop, no gain mismatch between blocks.

Topology resistances: r_trunk = r_branch = r0, r_tap = r0 / 4.
Writes results/step4/pilot.csv and pilot_slots.json.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from reram_sim.evaluator import build_chip, evaluate  # noqa: E402
from reram_sim.hardware import branched_chain  # noqa: E402
from reram_sim.physics import ArrayPhysics  # noqa: E402
from reram_sim.qmlp import QuantMLP, accuracy, load_data  # noqa: E402
from reram_sim.timing import TimingModel  # noqa: E402
from reram_sim.workload import earliest_legal_schedule, partition_mlp, sequential_schedule  # noqa: E402

OUT = os.path.join(ROOT, "results", "step4")
R0_GRID = [0.003, 0.01, 0.03, 0.1, 0.3]  # ohms
CAPS = [2, 4, 7]
TOPOLOGIES = {"two_branch": (2, 16), "common_trunk": (1, 32)}


def placements(wl, n_branches, per_branch):
    fill = {b.id: b.id for b in wl.blocks}
    out = {"fill": fill}
    if n_branches == 2:
        out["alternate"] = {b.id: (b.id % 2) * per_branch + b.id // 2 for b in wl.blocks}
    return out


def main(chip_seeds=(0, 1, 2)):
    os.makedirs(OUT, exist_ok=True)
    qm, d = QuantMLP.load(), load_data()
    phys = ArrayPhysics()
    wl = partition_mlp(qm.dims, phys.rows, phys.cols)
    tm = TimingModel()
    xs, xt = qm.quantize_input(d["x_search"]), qm.quantize_input(d["x_test"])
    sw = {"search": accuracy(qm.forward_codes(xs), d["y_search"]),
          "test": accuracy(qm.forward_codes(xt), d["y_test"])}
    rows, slots_dump = [], {}
    seq_correct: dict = {}
    t0 = time.time()
    for seed in chip_seeds:
        chip = build_chip(qm, wl, phys, d["x_calib"], chip_seed=seed)
        for topo, (nb, per) in TOPOLOGIES.items():
            for r0 in R0_GRID:
                hw = branched_chain(nb, per, r0, r0, r0 / 4, phys.rows, phys.cols, phys.v_read)
                for pname, p in placements(wl, nb, per).items():
                    scheds = {"sequential": sequential_schedule(wl)}
                    scheds.update({f"cap{c}": earliest_legal_schedule(hw, wl, p, c) for c in CAPS})
                    scheds["max_overlap"] = earliest_legal_schedule(hw, wl, p)
                    for sname, s in scheds.items():
                        modes = ["actual", "layer_mean"] if sname != "sequential" else ["actual"]
                        for mode in modes:
                            if seed != 0 and (mode != "actual" or sname.startswith("cap")):
                                continue  # extra chip seeds: headline comparison only
                            rs = evaluate(chip, hw, p, s, xs, alpha_mode=mode)
                            rt = evaluate(chip, hw, p, s, xt, alpha_mode=mode, record_errors=False)
                            summ = rs.slot_summary(s)
                            l0 = wl.reads_of_layer(0)
                            correct = rs.logits.argmax(1) == d["y_search"]
                            key = (seed, topo, r0, pname)
                            if sname == "sequential":
                                seq_correct[key] = correct
                            n_disc = int(np.sum(correct != seq_correct[key]))
                            rows.append({
                                "chip_seed": seed, "topology": topo, "r0_ohm": r0, "placement": pname,
                                "schedule": sname, "alpha_mode": mode, "n_slots": s.n_slots,
                                "latency_ns": 1e9 * tm.latency(wl, s),
                                "loss_search_pp": sw["search"] - rs.accuracy(d["y_search"]),
                                "loss_test_pp": sw["test"] - rt.accuracy(d["y_test"]),
                                "max_slot_mean_drop_pct": max(x["mean_drop_pct"] for x in summ),
                                "max_drop_pct": max(x["max_drop_pct"] for x in summ),
                                "max_alpha_spread_pct": max(x["alpha_spread_pct"] for x in summ),
                                "warn_frac": max(x["warn_frac"] for x in summ),
                                "invalid_frac": max(x["invalid_frac"] for x in summ),
                                "mean_err_alone_L0_pct": 100 * np.mean([rs.reads[r].err_alone for r in l0]),
                                "mean_err_sched_L0_pct": 100 * np.mean([rs.reads[r].err_scheduled for r in l0]),
                                # images whose correctness differs from the sequential schedule
                                # (search set); paired-difference SE = sqrt(n) / N in pp
                                "n_flips_vs_seq": n_disc,
                                "paired_se_pp": 100 * np.sqrt(n_disc) / len(correct),
                                "rail_mode": "exact",
                            })
                            if seed == 0 and mode == "actual" and sname in ("max_overlap", "cap4"):
                                slots_dump[f"{topo}|{r0}|{pname}|{sname}"] = summ
    chip = build_chip(qm, wl, phys, d["x_calib"], chip_seed=0)
    rail_cmp = []
    for r0 in R0_GRID:
        hw = branched_chain(2, 16, r0, r0, r0 / 4, phys.rows, phys.cols, phys.v_read)
        p = placements(wl, 2, 16)["fill"]
        s = earliest_legal_schedule(hw, wl, p)
        res = {m: evaluate(chip, hw, p, s, xs, rail_mode=m, record_errors=False) for m in ("exact", "first_order")}
        drops = {m: max(x["mean_drop_pct"] for x in res[m].slot_summary(s)) for m in res}
        rail_cmp.append({"r0_ohm": r0, **{f"loss_{m}_pp": sw["search"] - res[m].accuracy(d["y_search"]) for m in res},
                         **{f"max_slot_mean_drop_{m}_pct": v for m, v in drops.items()}})
    with open(os.path.join(OUT, "pilot_rail_mode.json"), "w") as f:
        json.dump(rail_cmp, f, indent=1)
    print(f"{len(rows)} evaluations in {time.time() - t0:.0f}s; A_SW search {sw['search']:.2f}% test {sw['test']:.2f}%")
    with open(os.path.join(OUT, "pilot.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(os.path.join(OUT, "pilot_slots.json"), "w") as f:
        json.dump(slots_dump, f, indent=1)

    # console summary, chip seed 0
    def get(topo, r0, pl, sc, mode="actual", seed=0):
        return next(r for r in rows if (r["topology"], r["r0_ohm"], r["placement"], r["schedule"],
                                        r["alpha_mode"], r["chip_seed"]) == (topo, r0, pl, sc, mode, seed))

    lat = {sc: get("two_branch", R0_GRID[0], "fill", sc)["latency_ns"]
           for sc in ["sequential", "cap2", "cap4", "cap7", "max_overlap"]}
    print("latency ns:", {k: round(v) for k, v in lat.items()})
    print("\nsearch-set loss pp (test-set loss pp in parentheses), chip seed 0")
    hdr = f"{'topology':13s} {'place':9s} {'r0':>6s} | " + " | ".join(
        f"{s:>13s}" for s in ["sequential", "cap2", "cap4", "cap7", "max_overlap", "max:layermean"]
    ) + " | max-ovl drop% (max) spread%"
    print(hdr)
    for topo, (nb, per) in TOPOLOGIES.items():
        for pl in ["fill", "alternate"] if nb == 2 else ["fill"]:
            for r0 in R0_GRID:
                cells = []
                for sc in ["sequential", "cap2", "cap4", "cap7", "max_overlap"]:
                    r = get(topo, r0, pl, sc)
                    cells.append(f"{r['loss_search_pp']:5.2f} ({r['loss_test_pp']:5.2f})")
                r = get(topo, r0, pl, "max_overlap", "layer_mean")
                cells.append(f"{r['loss_search_pp']:5.2f} ({r['loss_test_pp']:5.2f})")
                m = get(topo, r0, pl, "max_overlap")
                print(f"{topo:13s} {pl:9s} {r0:6.3f} | " + " | ".join(cells) +
                      f" | {m['max_slot_mean_drop_pct']:5.2f} ({m['max_drop_pct']:5.1f}) {m['max_alpha_spread_pct']:5.2f}")
    print("\npaired SE (pp) of max_overlap vs sequential, two_branch/fill, seed 0: " + "  ".join(
        f"r0={r0}: {get('two_branch', r0, 'fill', 'max_overlap')['paired_se_pp']:.2f}"
        f" ({get('two_branch', r0, 'fill', 'max_overlap')['n_flips_vs_seq']} flips)" for r0 in R0_GRID))
    print("first-order vs exact rail (two_branch/fill/max_overlap): " + "  ".join(
        f"r0={c['r0_ohm']}: drop {c['max_slot_mean_drop_exact_pct']:.1f}/{c['max_slot_mean_drop_first_order_pct']:.1f}% "
        f"loss {c['loss_exact_pp']:.2f}/{c['loss_first_order_pp']:.2f}" for c in rail_cmp))
    print("\nother chip seeds (two_branch/fill): sequential vs max_overlap search loss pp")
    for seed in chip_seeds[1:]:
        print(f"seed {seed}: " + "  ".join(
            f"r0={r0}: {get('two_branch', r0, 'fill', 'sequential', seed=seed)['loss_search_pp']:.2f}"
            f"->{get('two_branch', r0, 'fill', 'max_overlap', seed=seed)['loss_search_pp']:.2f}"
            for r0 in R0_GRID))


if __name__ == "__main__":
    main()
