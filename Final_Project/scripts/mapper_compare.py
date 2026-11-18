"""Plan Step 7: compare the mapper with the baselines.

For each encoding, topology file, resistance setting and supply-loss budget,
run on the same search chips (programming-error seeds 0, 1, 2) and search set
(the first 5000 Fashion-MNIST test images):
  cap_sweep       packed placement, unsplit rows; the fastest schedule with at
                  most k reads per slot that meets the budget
  serialize_only  packed placement, unsplit rows; bit-plane order, then
                  serialization and cleanup
  full            rows per read + placement + bit-plane order + serialization
                  + cleanup (reram_sim/mapper.py); rows per array stays at 128
                  unless --array-split is given
Every decision uses the worst search chip: a mapping meets the budget only if
A_ref,k - A_HW,k <= budget on each of chips 0-2, where A_ref,k is chip k's
unsplit partition with no drop. The chosen mapping is then evaluated once on
the test set (the other 5000 images) on the search chips and, unchanged, on
held-out chips 3 and 4, which the search never saw.

Decided 2026-11-16: search on chips 0-2 with held-out chips 3-4; search/test
5000/5000 images (was 2000/8000: a few borderline images decided close
calls); full simulates only the climb's best placement (was the top 8, which
were near-copies); the main comparison keeps 128 rows per array, and
--array-split runs full with across-array splits allowed as a separate
variant (results/mapper/with_array_splits/), because a split is a separate
write whose programming error the reference does not share.

Topology files hold resistances at r0 = 0.01 ohm; r0 is swept by scaling
every resistance by r0 / 0.01. The independent-supply topologies also get
r0 = 0.1 ohm, since their drop stays small over the common grid.

Usage: python scripts/mapper_compare.py --warm [--enc e1,e2]
       python scripts/mapper_compare.py [--enc e1,e2] [--topo t1,t2] [--r0 a,b]
           [--budget a,b] [--method m1,m2] [--tag name] [--log] [--array-split]
       python scripts/mapper_compare.py --merge tag1,tag2,... [--array-split]
--warm builds (CrossSim, cached on disk) every chip the comparison can need:
all row settings that fit 16 arrays, chips 0-4. Run it once per encoding
before starting parallel jobs, so jobs never build the same matrices at once.
A run writes results/mapper/compare[_<tag>].csv and runs[_<tag>].jsonl
(placement, schedule and search log of every run); with --array-split, into
results/mapper/with_array_splits/. --merge concatenates tagged results into
compare.csv and runs.jsonl of the same folder.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from reram_sim import mapper as M  # noqa: E402
from reram_sim.qmlp import QuantMLP, load_data  # noqa: E402
from reram_sim.topology import load_topology  # noqa: E402

OUT_MAIN = os.path.join(ROOT, "results", "mapper")
OUT_SPLIT = os.path.join(OUT_MAIN, "with_array_splits")
N_SEARCH_IMAGES = 5000  # of the 10000 test images; the other 5000 are the test set
ENCODINGS = ["offset_digital", "differential", "offset_unit"]
HEADROOM = {"offset_digital": 0.9, "differential": 1.0, "offset_unit": 0.9}  # scripts/option2_headroom.py
TOPOLOGIES = ["4x4", "2x8", "4x4_independent", "16_supplies"]
R0_GRID = [0.001, 0.003, 0.01, 0.03]
R0_EXTRA = {"4x4_independent": [0.1], "16_supplies": [0.1]}  # added to the default grid only
R0_FILE = 0.01
BUDGETS = [0.5, 1.0, 2.0]
SEARCH_SEEDS = (0, 1, 2)
HELDOUT_SEEDS = (3, 4)
ALL_SEEDS = SEARCH_SEEDS + HELDOUT_SEEDS


def arg_list(args, flag, default, conv=str):
    if flag not in args:
        return default
    return [conv(v) for v in args[args.index(flag) + 1].split(",")]


def write_csv(path, rows_out):
    keys = []
    for r in rows_out:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows_out:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {len(rows_out)} rows to {path}")


def merge(tags, out):
    rows_out = []
    with open(os.path.join(out, "runs.jsonl"), "w") as jf:
        for t in tags:
            with open(os.path.join(out, f"runs_{t}.jsonl")) as f:
                for line in f:
                    jf.write(line)
                    rec = json.loads(line)
                    rows_out.append({k: v for k, v in rec.items()
                                     if k not in ("placement", "schedule", "candidates", "log")})
    write_csv(os.path.join(out, "compare.csv"), rows_out)


def warm(qm, d, data, encs):
    """Build every chip the comparison can need (disk-cached CrossSim matrices)."""
    topo = load_topology(os.path.join(ROOT, "topologies", f"{TOPOLOGIES[0]}.json"))
    for enc in encs:
        phys = topo.physics(enc, HEADROOM[enc])
        prob = M.Problem(qm, phys, topo.hardware(phys), d["x_calib"], data, 0.0)
        fits = [c["rows"] for c in M.row_candidates(prob) if c["base_latency_ns"] is not None]
        for seed in ALL_SEEDS:
            for rows in fits:
                t = time.time()
                prob.chip(rows, seed)
                print(f"warm {enc} chip {seed} rows {rows}: {time.time() - t:.0f}s", flush=True)
            for split in data:
                prob.a_ref(split, seed)


def main(args):
    array_split = "--array-split" in args
    OUT = OUT_SPLIT if array_split else OUT_MAIN
    if "--merge" in args:
        return merge(arg_list(args, "--merge", []), OUT)
    encs = arg_list(args, "--enc", ENCODINGS)
    qm, d = QuantMLP.load(), load_data(n_search=N_SEARCH_IMAGES)
    data = {"search": (qm.quantize_input(d["x_search"]), d["y_search"]),
            "test": (qm.quantize_input(d["x_test"]), d["y_test"])}
    if "--warm" in args:
        return warm(qm, d, data, encs)
    topos = arg_list(args, "--topo", TOPOLOGIES)
    budgets = arg_list(args, "--budget", BUDGETS, float)
    methods = arg_list(args, "--method", list(M.METHODS))
    tag = arg_list(args, "--tag", [""])[0]
    show_log = "--log" in args
    os.makedirs(OUT, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    csv_path, jsonl_path = os.path.join(OUT, f"compare{suffix}.csv"), os.path.join(OUT, f"runs{suffix}.jsonl")
    rows_out, t0 = [], time.time()
    with open(jsonl_path, "w") as jf:
        for enc in encs:
            cache: dict = {}  # chips and reference accuracies, shared by every problem of this encoding
            for tname in topos:
                topo = load_topology(os.path.join(ROOT, "topologies", f"{tname}.json"))
                phys = topo.physics(enc, HEADROOM[enc])
                n_unsplit = len(M.Problem(qm, phys, topo.hardware(phys), d["x_calib"], data, 0.0)
                                .workload((phys.rows, phys.rows)).blocks)
                if n_unsplit > topo.n_arrays:
                    print(f"{enc} {tname}: the unsplit partition needs {n_unsplit} arrays, "
                          f"the topology has {topo.n_arrays}; skipped", flush=True)
                    continue
                for r0 in arg_list(args, "--r0", R0_GRID + R0_EXTRA.get(tname, []), float):
                    hw = topo.hardware(phys, scale=r0 / R0_FILE)
                    for budget in budgets:
                        for meth in methods:
                            prob = M.Problem(qm, phys, hw, d["x_calib"], data, budget,
                                             search_seeds=SEARCH_SEEDS, array_split=array_split, cache=cache)
                            ts = time.time()
                            r = M.METHODS[meth](prob)
                            rec = {
                                "encoding": enc, "headroom_s": HEADROOM[enc], "topology": tname,
                                "n_arrays": topo.n_arrays, "r0_ohm": r0, "budget_pp": budget, "method": meth,
                                "array_split": int(array_split), "feasible": int(r.feasible),
                                "n_sim": r.n_sim, "chips_per_sim": len(SEARCH_SEEDS),
                                "n_search_images": len(data["search"][1]), "n_test_images": len(data["test"][1]),
                                "search_s": round(time.time() - ts, 1),
                            }
                            for k in ALL_SEEDS:
                                rec[f"a_ref_test_chip{k}"] = prob.a_ref("test", k)
                            if r.feasible:
                                wl = prob.workload(r.rows)
                                no_drop = M.Problem(qm, phys, hw.with_supply_scale(0.0), d["x_calib"], data,
                                                    budget, search_seeds=SEARCH_SEEDS, cache=cache)
                                rec.update({
                                    "rows_per_array": r.rows[0], "rows_per_read": r.rows[1],
                                    "arrays_used": len(wl.blocks), "n_slots": r.schedule.n_slots,
                                    "max_reads_per_slot": max(len(x) for x in r.schedule.slots),
                                    "latency_ns": r.latency_ns,
                                    "supply_loss_search_pp": r.supply_loss_pp,  # worst search chip
                                    # the part of the loss that the row split itself costs (no supply drop)
                                    "split_floor_pp": no_drop.supply_loss(r.rows, r.placement, r.schedule),
                                })
                                for k, v in zip(SEARCH_SEEDS, prob.chip_losses(r.rows, r.placement, r.schedule)):
                                    rec[f"supply_loss_search_chip{k}_pp"] = v
                                test = {k: prob.supply_loss(r.rows, r.placement, r.schedule, "test", seed=k)
                                        for k in ALL_SEEDS}
                                for k, v in test.items():
                                    rec[f"supply_loss_test_chip{k}_pp"] = v
                                rec["test_worst_search_chips_pp"] = max(test[k] for k in SEARCH_SEEDS)
                                rec["test_worst_heldout_pp"] = max(test[k] for k in HELDOUT_SEEDS)
                                rec["meets_budget_test_search_chips"] = int(rec["test_worst_search_chips_pp"] <= budget)
                                rec["meets_budget_test_heldout"] = int(rec["test_worst_heldout_pp"] <= budget)
                            rows_out.append(rec)
                            jf.write(json.dumps({**rec, "placement": r.placement,
                                                 "schedule": r.schedule.slots if r.schedule else None,
                                                 "candidates": r.candidates, "log": r.log}) + "\n")
                            jf.flush()
                            lat = f"{r.latency_ns:6.0f} ns" if r.feasible else "infeasible"
                            print(f"{enc:14s} {tname:15s} r0 {r0:<6g} budget {budget:<4g} {meth:14s} {lat} "
                                  f"rows {r.rows} n_sim {r.n_sim:3d}  [{time.time() - t0:.0f}s]", flush=True)
                            if show_log:
                                print("\n".join("    " + x for x in r.log), flush=True)
    write_csv(csv_path, rows_out)


if __name__ == "__main__":
    main(sys.argv[1:])
