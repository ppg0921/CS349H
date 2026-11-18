"""Split floor per chip: the no-drop accuracy loss of each row setting against
the chip's unsplit reference (supply resistance zero, sequential schedule),
with the images that each setting classifies differently from the reference.

Same images as scripts/mapper_compare.py (search = first 5000 test images,
test = the other 5000), chips 0-4. Across-array splits (64 rows per array) are
separate writes with their own programming error; splits over time (128 rows
per array, fewer per read) read the reference's own cells.

Usage: python scripts/mapper_split_floor.py [encoding]   (default offset_digital)
Writes results/mapper/split_floor_<encoding>.csv and prints a table.
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from reram_sim import mapper as M  # noqa: E402
from reram_sim.evaluator import evaluate  # noqa: E402
from reram_sim.qmlp import QuantMLP, load_data  # noqa: E402
from reram_sim.topology import load_topology  # noqa: E402
from reram_sim.workload import sequential_schedule  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from mapper_compare import ALL_SEEDS, HEADROOM, N_SEARCH_IMAGES, OUT_MAIN  # noqa: E402


def main(enc: str = "offset_digital"):
    qm, d = QuantMLP.load(), load_data(n_search=N_SEARCH_IMAGES)
    data = {"search": (qm.quantize_input(d["x_search"]), d["y_search"]),
            "test": (qm.quantize_input(d["x_test"]), d["y_test"])}
    topo = load_topology(os.path.join(ROOT, "topologies", "4x4.json"))  # chips do not depend on the topology
    phys = topo.physics(enc, HEADROOM[enc])
    hw0 = topo.hardware(phys).with_supply_scale(0.0)
    prob = M.Problem(qm, phys, hw0, d["x_calib"], data, 1.0)
    fits = [c["rows"] for c in M.row_candidates(prob) if c["base_latency_ns"] is not None]

    def correct(rows, split, seed):
        wl = prob.workload(rows)
        x, y = data[split]
        r = evaluate(prob.chip(rows, seed), hw0, M.packed(wl), sequential_schedule(wl), x,
                     alpha_mode="none", record_errors=False)
        return r.logits.argmax(1) == y

    out = []
    for split in data:
        for seed in ALL_SEEDS:
            ref = correct(prob.unsplit, split, seed)
            for rows in fits:
                if rows == prob.unsplit:
                    continue
                ok = correct(rows, split, seed)
                lost, gained, n = int(np.sum(ref & ~ok)), int(np.sum(~ref & ok)), len(ok)
                out.append({"encoding": enc, "split": split, "chip": seed, "rows_per_array": rows[0],
                            "rows_per_read": rows[1], "a_ref": 100 * ref.mean(), "lost": lost, "gained": gained,
                            "floor_pp": 100 * (lost - gained) / n, "paired_se_pp": 100 * np.sqrt(lost + gained) / n})
    path = os.path.join(OUT_MAIN, f"split_floor_{enc}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {path}")
    print(f"{enc}: no-drop loss against the unsplit reference (pp) [images lost / gained]")
    for split in data:
        print(f"--- {split} ({len(data[split][1])} images)")
        for rows in fits:
            if rows == prob.unsplit:
                continue
            cells = [r for r in out if r["split"] == split and (r["rows_per_array"], r["rows_per_read"]) == rows]
            print(f"  {str(rows):10s} " + " | ".join(
                f"chip {r['chip']}: {r['floor_pp']:+5.2f} [{r['lost']}/{r['gained']}]" for r in cells))


if __name__ == "__main__":
    main(*sys.argv[1:])
