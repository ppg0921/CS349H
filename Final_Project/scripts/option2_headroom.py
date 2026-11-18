"""Option 2 headroom sweep: how far to lower the top of the weight mapping
(g_top, physics.py "Headroom") so IR-drop pre-distortion does not have to clip.

Pre-distortion with the full device range clips the far cells that store
large values (they would need more than G_max), and the clipped floor of the
offset encodings is above the 3 pp go/no-go limit. Here, for
g_top = G_min + s (G_max - G_min), s in S_GRID:
  clipped     fraction of cells pre-distortion cannot fully correct
  floor       loss vs A_SW, alpha = 1, sequential schedule, programming error
              + 1 ohm wire R, pre-distorted, chip seeds 0 / 1 / 2
  prog_only   the same without wire resistance: what a smaller dG costs
              through programming error alone
  i_plane     mean nominal current of a layer-0 bit-plane read (calibration
              images), i.e. the supply load
  rms_err     RMS over all cells, blocks and chips of M_eff - ideal (weight
              units) of the programmed chip: the total static error, from
              clipping AND programming error. Label-free.
  rms_prog    the same without wire resistance
Selection rules (both recorded):
  by_clip          the largest s at which pre-distortion clips < CLIP_LIMIT
                   of the cells (declared first; ignores that a smaller dG
                   makes programming error relatively larger)
  by_static_error  the s with the smallest rms_err (balances both sources)

Usage: python scripts/option2_headroom.py offset_digital [offset_unit ...]
Writes results/option2/headroom_<encoding>.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict, replace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from reram_sim.backends import effective_matrix, ideal_matrix, predistort  # noqa: E402
from reram_sim.evaluator import block_seed, build_chip, evaluate, read_input  # noqa: E402
from reram_sim.hardware import branched_chain  # noqa: E402
from reram_sim.physics import ArrayPhysics  # noqa: E402
from reram_sim.qmlp import QuantMLP, accuracy, load_data  # noqa: E402
from reram_sim.workload import partition_mlp, sequential_schedule  # noqa: E402

OUT = os.path.join(ROOT, "results", "option2")
S_GRID = [1.0, 0.9, 0.8, 0.7, 0.6]
CLIP_LIMIT = 1e-3
SEEDS = (0, 1, 2)


def g_top_for(base: ArrayPhysics, s: float):
    return None if s == 1.0 else base.g_min + s * (base.g_max - base.g_min)


def main(encodings):
    os.makedirs(OUT, exist_ok=True)
    qm, d = QuantMLP.load(), load_data()
    xs = qm.quantize_input(d["x_search"])
    a_sw = accuracy(qm.forward_codes(xs), d["y_search"])
    calib = qm.quantize_input(d["x_calib"])
    t0 = time.time()

    def floor(phys, seed, pre):
        wl = partition_mlp(qm.dims, phys.rows, phys.cols, phys.cols_per_output, phys.extra_cols, phys.input_bits)
        hw = branched_chain(4, 4, 0.0, 0.0, 0.0, phys.rows, phys.physical_cols, phys.v_read)
        p = {b.id: b.id for b in wl.blocks}
        chip = build_chip(qm, wl, phys, d["x_calib"], chip_seed=seed, predistort_ir=pre)
        res = evaluate(chip, hw, p, sequential_schedule(wl), xs, alpha_mode="none", record_errors=False)
        return a_sw - res.accuracy(d["y_search"]), chip

    for enc in encodings:
        base = ArrayPhysics(encoding=enc)
        rows = []
        for s in S_GRID:
            phys = replace(base, g_top=g_top_for(base, s))
            wl = partition_mlp(qm.dims, phys.rows, phys.cols, phys.cols_per_output, phys.extra_cols, phys.input_bits)
            infos = [predistort(phys, qm.W_int[b.layer][b.out_range[0]:b.out_range[1], b.in_range[0]:b.in_range[1]])[1]
                     for b in wl.blocks]
            n = sum(i.n_cells for i in infos)
            both, chip = [], None
            for seed in SEEDS:
                loss, c = floor(phys, seed, pre=True)
                both.append(loss)
                chip = chip or c
            prog = [floor(replace(phys, rp_row=0.0, rp_col=0.0), seed, pre=False)[0] for seed in SEEDS]
            cur = []
            for rid in wl.reads_of_layer(0):
                bm = chip.blocks[wl.reads[rid].block]
                i0, i1 = bm.block.in_range
                x, _ = read_input(wl, rid, calib[:, i0:i1], qm.code_max)
                r0, r1 = wl.row_range(rid)
                cur.append(float(np.mean(x @ bm.g_row[r0:r1])) * phys.v_read)
            def rms(ph, pre):
                e = [effective_matrix(ph, qm.W_int[b.layer][b.out_range[0]:b.out_range[1], b.in_range[0]:b.in_range[1]],
                                      block_seed(seed, b.id), predistort_ir=pre)
                     - ideal_matrix(ph, qm.W_int[b.layer][b.out_range[0]:b.out_range[1], b.in_range[0]:b.in_range[1]])
                     for seed in SEEDS for b in wl.blocks]
                return float(np.sqrt(np.mean(np.concatenate([x.ravel() for x in e]) ** 2)))

            row = {
                "s": s,
                "rms_err": rms(phys, True), "rms_prog": rms(replace(phys, rp_row=0.0, rp_col=0.0), False), "g_top_uS": 1e6 * phys.g_map_max, "dG_uS": 1e6 * phys.dG, "offset_units": phys.offset_units,
                "clipped_frac": sum(i.n_clipped for i in infos) / n,
                "mean_abs_err_before": sum(i.mean_abs_err_before * i.n_cells for i in infos) / n,
                "mean_abs_err_after": sum(i.mean_abs_err * i.n_cells for i in infos) / n,
                "all_converged": all(i.converged for i in infos),
                "floor_search_pp": both, "floor_mean_pp": float(np.mean(both)),
                "prog_only_search_pp": prog, "prog_only_mean_pp": float(np.mean(prog)),
                "i_plane_L0_mA": 1e3 * float(np.mean(cur)),
                "blocks": [asdict(i) for i in infos],
            }
            rows.append(row)
            print(f"{enc:15s} s {s:.1f} (g_top {row['g_top_uS']:5.1f} uS, c {phys.offset_units:5.2f}): "
                  f"clipped {100 * row['clipped_frac']:5.2f}%  err {row['mean_abs_err_before']:.3f} -> "
                  f"{row['mean_abs_err_after']:.4f}  floor " + " / ".join(f"{v:4.2f}" for v in both)
                  + f" (mean {row['floor_mean_pp']:.2f})  prog only mean {row['prog_only_mean_pp']:.2f}  "
                  f"rms err {row['rms_err']:.3f} (prog only {row['rms_prog']:.3f})  "
                  f"I_plane {row['i_plane_L0_mA']:.2f} mA   ({time.time() - t0:.0f}s)", flush=True)
        ok = [r for r in rows if r["clipped_frac"] < CLIP_LIMIT]
        by_clip = max(ok, key=lambda r: r["s"])["s"] if ok else None
        by_err = min(rows, key=lambda r: r["rms_err"])["s"]
        with open(os.path.join(OUT, f"headroom_{enc}.json"), "w") as f:
            json.dump({"A_SW_search": a_sw, "clip_limit": CLIP_LIMIT, "rows": rows,
                       "s_by_clip": by_clip, "s_by_static_error": by_err}, f, indent=1)
        print(f"{enc}: s by clip rule = {by_clip}; s by smallest static error = {by_err}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["offset_digital"])
