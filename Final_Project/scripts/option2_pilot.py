"""Option 2 pilot: bit-serial inputs, three encodings, rows per read, and
plane-aware overlap.

Fixed: Fashion-MNIST MLP 784-128-10 (4-bit weights/inputs), 128-row arrays,
CrossSim programming error (RRAMWan) + 1 ohm wire resistance with IR-drop
pre-distortion (backends.predistort, clipped at G_max), fixed 8-bit ADC
per block, exact rail solve, t_read = 100 ns per read (one bit plane).

Sweep
  encoding       offset_digital (main), differential (contrast), offset_unit (control)
  rows_per_read  128, 64, 32 (fewer enabled rows: less current per read, more reads)
  topology       4x4 (4 branches x 4 arrays) and 2x8; r_trunk = r_branch = r0, r_tap = r0 / 4
  r0             0.001, 0.003, 0.01, 0.03 ohm
  placement      packed (block i on array i: fills a branch before the next)
                 spread (round-robin over branches)
  schedule       sequential; cap2; cap4 (earliest legal, at most k reads per slot);
                 max_overlap (earliest legal: in each slot every block applies the
                 same input bit); staggered (same latency as max_overlap, each
                 block's bit-plane order rotated so co-scheduled blocks apply
                 different bits)
Chip seed 0 for every configuration; chip seeds 1 and 2 for the 4x4 topology
with sequential / max_overlap / staggered.

Per chip the floor (alpha = 1) is also evaluated, so supply_loss_pp =
loss_pp - floor_pp isolates what the shared supply costs.

Headroom: per encoding, the top of the weight mapping as a fraction s of the
device range (physics.py "Headroom", chosen in scripts/option2_headroom.py).
Usage: python scripts/option2_pilot.py [enc=s ...] [--only enc[,enc]]
Writes results/option2/pilot[_<enc>].csv.
"""

from __future__ import annotations

import csv
import os
import sys
import time

from dataclasses import replace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from reram_sim.evaluator import build_chip, evaluate  # noqa: E402
from reram_sim.hardware import branched_chain  # noqa: E402
from reram_sim.physics import ArrayPhysics  # noqa: E402
from reram_sim.qmlp import QuantMLP, accuracy, load_data  # noqa: E402
from reram_sim.timing import TimingModel  # noqa: E402
from reram_sim.workload import (  # noqa: E402
    earliest_legal_schedule,
    partition_mlp,
    sequential_schedule,
    staggered_priority,
)

OUT = os.path.join(ROOT, "results", "option2")
ENCODINGS = ["offset_digital", "differential", "offset_unit"]
ROWS_PER_READ = [128, 64, 32]
TOPOLOGIES = {"4x4": (4, 4), "2x8": (2, 8)}
R0_GRID = [0.001, 0.003, 0.01, 0.03]
SCHEDULES = ["sequential", "cap2", "cap4", "max_overlap", "staggered"]
EXTRA_SEEDS = (1, 2)
EXTRA_SCHEDULES = ("sequential", "max_overlap", "staggered")


def workload(phys: ArrayPhysics, dims, rows_per_read):
    return partition_mlp(dims, phys.rows, phys.cols, phys.cols_per_output, phys.extra_cols,
                         phys.input_bits, None if rows_per_read == phys.rows else rows_per_read)


def placements(wl, n_branches, per_branch):
    return {
        "packed": {b.id: b.id for b in wl.blocks},
        "spread": {b.id: (b.id % n_branches) * per_branch + b.id // n_branches for b in wl.blocks},
    }


def schedules(hw, wl, p):
    return {
        "sequential": sequential_schedule(wl),
        "cap2": earliest_legal_schedule(hw, wl, p, 2),
        "cap4": earliest_legal_schedule(hw, wl, p, 4),
        "max_overlap": earliest_legal_schedule(hw, wl, p),
        "staggered": earliest_legal_schedule(hw, wl, p, priority=staggered_priority(wl)),
    }


def physics(enc, s=1.0):
    base = ArrayPhysics(encoding=enc)
    return base if s == 1.0 else replace(base, g_top=base.g_min + s * (base.g_max - base.g_min))


def main(headroom_s: dict, encodings: list[str]):
    os.makedirs(OUT, exist_ok=True)
    qm, d = QuantMLP.load(), load_data()
    xs, xt = qm.quantize_input(d["x_search"]), qm.quantize_input(d["x_test"])
    ys, yt = d["y_search"], d["y_test"]
    sw = {"search": accuracy(qm.forward_codes(xs), ys), "test": accuracy(qm.forward_codes(xt), yt)}
    tm = TimingModel()
    rows, t0 = [], time.time()
    for enc in encodings:
        phys = physics(enc, headroom_s[enc])
        for rpr in ROWS_PER_READ:
            wl = workload(phys, qm.dims, rpr)
            l0 = wl.reads_of_layer(0)
            msb = [r for r in l0 if wl.reads[r].plane == phys.input_bits - 1]
            for seed in (0,) + EXTRA_SEEDS:
                chip = build_chip(qm, wl, phys, d["x_calib"], chip_seed=seed, predistort_ir=True)
                floor = None
                for topo, (nb, per) in TOPOLOGIES.items():
                    if seed != 0 and topo != "4x4":
                        continue
                    for r0 in R0_GRID:
                        hw = branched_chain(nb, per, r0, r0, r0 / 4, phys.rows, phys.physical_cols, phys.v_read)
                        for pname, p in placements(wl, nb, per).items():
                            scheds = schedules(hw, wl, p)
                            if floor is None:
                                floor = {k: sw[k] - evaluate(chip, hw, p, scheds["sequential"], x,
                                                             alpha_mode="none", record_errors=False).accuracy(y)
                                         for k, x, y in [("search", xs, ys), ("test", xt, yt)]}
                            seq_correct = None
                            for sname in SCHEDULES:
                                if seed != 0 and sname not in EXTRA_SCHEDULES:
                                    continue
                                s = scheds[sname]
                                rs = evaluate(chip, hw, p, s, xs, record_errors=False)
                                rt = evaluate(chip, hw, p, s, xt, record_errors=False)
                                correct = rs.logits.argmax(1) == ys
                                if sname == "sequential":
                                    seq_correct = correct
                                n_flip = int(np.sum(correct != seq_correct))
                                summ = rs.slot_summary(s)
                                loss_s = sw["search"] - rs.accuracy(ys)
                                rows.append({
                                    "encoding": enc, "headroom_s": headroom_s[enc],
                                    "rows_per_read": rpr, "chip_seed": seed,
                                    "topology": topo, "r0_ohm": r0, "placement": pname, "schedule": sname,
                                    "n_reads": len(wl.reads), "n_slots": s.n_slots,
                                    "latency_ns": 1e9 * tm.latency(wl, s),
                                    "loss_search_pp": loss_s, "loss_test_pp": sw["test"] - rt.accuracy(yt),
                                    "floor_search_pp": floor["search"], "floor_test_pp": floor["test"],
                                    "supply_loss_search_pp": loss_s - floor["search"],
                                    "mean_drop_L0_pct": 100 * float(np.mean([1 - rs.reads[r].alpha for r in l0])),
                                    "mean_drop_L0_msb_pct": 100 * float(np.mean([1 - rs.reads[r].alpha for r in msb])),
                                    "max_slot_mean_drop_pct": max(x["mean_drop_pct"] for x in summ),
                                    "max_drop_pct": max(x["max_drop_pct"] for x in summ),
                                    "mean_load_L0_mA": 1e3 * float(np.mean([rs.reads[r].i_load for r in l0])),
                                    "n_flips_vs_seq": n_flip,
                                    "paired_se_pp": 100 * np.sqrt(n_flip) / len(correct),
                                })
                print(f"{enc:15s} rows {rpr:3d} seed {seed}: {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)
    name = "pilot" if encodings == ENCODINGS else "pilot_" + "_".join(encodings)
    with open(os.path.join(OUT, f"{name}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"A_SW search {sw['search']:.2f}% test {sw['test']:.2f}%; wrote {len(rows)} rows")


if __name__ == "__main__":
    args, only = sys.argv[1:], list(ENCODINGS)
    if "--only" in args:
        i = args.index("--only")
        only = args[i + 1].split(",")
        args = args[:i] + args[i + 2:]
    hs = {enc: 1.0 for enc in ENCODINGS}
    for a in args:
        k, v = a.split("=")
        if k not in hs:
            raise SystemExit(f"unknown encoding {k!r}")
        hs[k] = float(v)
    main(hs, only)
