"""Step 3.3/4 characterization on the trained classifier.

1. Effective-matrix validation against direct CrossSim reads on real blocks.
2. Cost: direct CrossSim per evaluation vs. effective-matrix evaluation.
3. Accuracy floor with no supply drop, split by within-array effect, and the
   fixed ADC range choice.
4. Nominal rail current per array read (sets the supply-resistance sweep).
Writes results/step4/characterization.json.
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from reram_sim.backends import CrossSimBlock  # noqa: E402
from reram_sim.evaluator import block_seed, build_chip, evaluate, layer_inputs_software  # noqa: E402
from reram_sim.hardware import branched_chain  # noqa: E402
from reram_sim.physics import ArrayPhysics  # noqa: E402
from reram_sim.qmlp import QuantMLP, accuracy, load_data  # noqa: E402
from reram_sim.workload import partition_mlp, sequential_schedule  # noqa: E402

OUT = os.path.join(ROOT, "results", "step4")
DEFAULT = ArrayPhysics()  # RRAMWan programming error + 1 ohm/segment wires
VARIANTS = {
    "adc_only": ArrayPhysics(programming_error=None, rp_row=0, rp_col=0),
    "prog_error": ArrayPhysics(rp_row=0, rp_col=0),
    "wire_R": ArrayPhysics(programming_error=None),
    "prog_error+wire_R": DEFAULT,
}


def main():
    os.makedirs(OUT, exist_ok=True)
    qm, d = QuantMLP.load(), load_data()
    wl = partition_mlp(qm.dims, DEFAULT.rows, DEFAULT.cols)
    hw0 = branched_chain(2, 16, 0, 0, 0, DEFAULT.rows, DEFAULT.cols, DEFAULT.v_read)
    p = {b.id: b.id for b in wl.blocks}
    seq = sequential_schedule(wl)
    xs, xt = qm.quantize_input(d["x_search"]), qm.quantize_input(d["x_test"])
    out: dict = {"A_SW_search": accuracy(qm.forward_codes(xs), d["y_search"]),
                 "A_SW_test": accuracy(qm.forward_codes(xt), d["y_test"])}
    print(f"A_SW search {out['A_SW_search']:.2f}%  test {out['A_SW_test']:.2f}%")

    # 1-2. validation and cost on a full block (0) and the 16-row block (12)
    sw_in = layer_inputs_software(qm, xs[:300])
    rng = np.random.default_rng(0)
    out["meff_validation"] = {}
    for bid in (0, 12, 14):
        b = wl.blocks[bid]
        (i0, i1), (o0, o1) = b.in_range, b.out_range
        W = qm.W_int[b.layer][o0:o1, i0:i1]
        blk = CrossSimBlock(DEFAULT, W, block_seed(0, bid))
        t = time.time()
        M = blk.effective_matrix()
        t_ext = time.time() - t
        x = sw_in[b.layer][:, i0:i1]
        alpha = rng.uniform(0.9, 1.0, len(x))
        t = time.time()
        direct = blk.read(x, alpha)
        t_dir = (time.time() - t) / len(x)
        err = np.abs((x @ M.T) * alpha[:, None] - direct).max() / np.abs(direct).max()
        dev = np.linalg.norm(x @ M.T - x @ W.T) / np.linalg.norm(x @ W.T)
        out["meff_validation"][b.name] = {
            "max_err_rel_to_max": float(err), "extract_s": t_ext,
            "direct_s_per_image": t_dir, "block_output_rel_dev_from_ideal": float(dev),
        }
        print(f"{b.name}: M_eff vs direct CrossSim max err {err:.2e} | extract {t_ext:.2f}s | "
              f"direct {1e3 * t_dir:.1f} ms/image | block error vs ideal {100 * dev:.1f}%")

    # 3. floor with no supply drop
    out["floor_pp"] = {}
    for name, phys in VARIANTS.items():
        row = {}
        for seed in (0, 1, 2) if name != "adc_only" else (0,):
            chip = build_chip(qm, wl, phys, d["x_calib"], chip_seed=seed)
            t = time.time()
            rs = evaluate(chip, hw0, p, seq, xs, alpha_mode="none", record_errors=False)
            t_eval = time.time() - t
            rt = evaluate(chip, hw0, p, seq, xt, alpha_mode="none", record_errors=False)
            row[seed] = {"search": out["A_SW_search"] - rs.accuracy(d["y_search"]),
                         "test": out["A_SW_test"] - rt.accuracy(d["y_test"]), "eval_s": t_eval}
        out["floor_pp"][name] = row
        print(f"floor [{name:18s}] loss pp (search/test) by chip seed: " +
              "  ".join(f"s{k}: {v['search']:.2f}/{v['test']:.2f}" for k, v in row.items()) +
              f"   (search-set eval {row[0]['eval_s'] * 1e3:.0f} ms)")
    out["adc_percentile"] = {}
    for pct in (99.0, 99.9, 99.99, 100.0):
        chip = build_chip(qm, wl, DEFAULT, d["x_calib"], chip_seed=0, adc_percentile=pct)
        ideal = build_chip(qm, wl, VARIANTS["adc_only"], d["x_calib"], adc_percentile=pct)
        loss = out["A_SW_search"] - evaluate(chip, hw0, p, seq, xs, alpha_mode="none",
                                             record_errors=False).accuracy(d["y_search"])
        loss_i = out["A_SW_search"] - evaluate(ideal, hw0, p, seq, xs, alpha_mode="none",
                                               record_errors=False).accuracy(d["y_search"])
        out["adc_percentile"][pct] = {"default_physics": loss, "adc_only": loss_i}
        print(f"ADC range = {pct}th pct of |ideal partial|: loss {loss:.2f} pp (adc only {loss_i:.2f})")

    # 4. loads
    chip = build_chip(qm, wl, DEFAULT, d["x_calib"])
    res = evaluate(chip, hw0, p, seq, xs, alpha_mode="none")
    loads = {wl.blocks[r].name: (1e3 * rec.i_load.mean(), 1e3 * rec.i_load.max())
             for r, rec in res.reads.items()}
    out["load_mA_mean_max"] = loads
    print("nominal rail current per read, mA (mean / max over search images):")
    print("  " + "  ".join(f"{k}: {m:.2f}/{x:.2f}" for k, (m, x) in loads.items()))
    out["block_err_no_supply"] = {wl.blocks[r].name: rec.err_no_supply for r, rec in res.reads.items()}
    print("block error vs ideal (no supply drop, incl. ADC):",
          " ".join(f"{100 * v:.1f}%" for v in out["block_err_no_supply"].values()))
    with open(os.path.join(OUT, "characterization.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
