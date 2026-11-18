"""Why offset encoding fails the floor: in-array wire IR drop on the offset current.

A  uniform offset blocks (every cell at one conductance), one active row, row
   wire only: CrossSim's column attenuation vs. the exact discrete ladder
   driver -r- cell1 -r- cell2 ... -r- cellN (cells to virtual ground).
   Then the same blocks with all rows active and column wires on.
B  floor with a per-column gain calibration: each column's average
   attenuation a_k = (column response to all rows on) / (ideal response),
   measured once after programming at the nominal rail and divided out
   digitally. It removes static in-array error; the shared-supply drop is
   dynamic (schedule- and data-dependent) and is NOT corrected by it.
C  floor vs. wire resistance per cell segment, uncalibrated, no programming error.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reram_sim.backends import CrossSimBlock, effective_matrix, ideal_matrix  # noqa: E402
from reram_sim.evaluator import build_chip, evaluate  # noqa: E402
from reram_sim.hardware import branched_chain  # noqa: E402
from reram_sim.physics import ArrayPhysics  # noqa: E402
from reram_sim.qmlp import QuantMLP, accuracy, load_data  # noqa: E402
from reram_sim.workload import partition_mlp, sequential_schedule  # noqa: E402


def ladder(g, r, n):
    """Exact node voltages / V0 of a driven resistive ladder with n cells of conductance g."""
    A = np.diag(np.full(n, g + 2 / r))
    A[-1, -1] = g + 1 / r
    A += np.diag(np.full(n - 1, -1 / r), 1) + np.diag(np.full(n - 1, -1 / r), -1)
    b = np.zeros(n)
    b[0] = 1 / r
    return np.linalg.solve(A, b)


def part_a():
    print("A  uniform offset blocks (128 x 128), CrossSim vs exact ladder, rp = 1 ohm")
    for w in [0.0, 3.0, -7.0]:
        W = np.full((128, 128), w)
        row_only = ArrayPhysics(encoding="offset_digital", programming_error=None, rp_row=1.0, rp_col=0.0)
        both = ArrayPhysics(encoding="offset_digital", programming_error=None)
        g = row_only.g_min + (w + row_only.w_max) * row_only.dG
        V = ladder(g, 1.0, 128)
        e = np.zeros((1, 128))
        e[0, 5] = 1
        ideal = ideal_matrix(row_only, W)
        a1 = CrossSimBlock(row_only, W, 0).read_analog(e)[0] / ideal[:, 5]
        a_all = CrossSimBlock(both, W, 0).read_analog(np.ones((1, 128)))[0] / ideal.sum(1)
        print(f"   w = {w:+.0f} (g = {g * 1e6:5.2f} uS): exact ladder mean {V.mean():.4f} far {V[-1]:.4f} | "
              f"CrossSim one row, row wire: mean {a1.mean():.4f} far {a1[-1]:.4f} | "
              f"all rows on, row + column wires: mean {a_all.mean():.4f} worst {a_all.min():.4f}")


def main():
    part_a()
    qm, d = QuantMLP.load(), load_data()
    xs, ys = qm.quantize_input(d["x_search"]), d["y_search"]
    A_SW = accuracy(qm.forward_codes(xs), ys)

    def floor(ph, seed=0, calibrate=False):
        wl = partition_mlp(qm.dims, ph.rows, ph.cols, ph.cols_per_output, ph.extra_cols, ph.input_bits)
        hw = branched_chain(4, 4, 0, 0, 0, ph.rows, ph.physical_cols, ph.v_read)
        p = {b.id: b.id for b in wl.blocks}
        chip = build_chip(qm, wl, ph, d["x_calib"], chip_seed=seed)
        if calibrate:
            for bm in chip.blocks:
                n_in = bm.W_int.shape[1]
                ones = np.ones(n_in)
                a = (bm.M_eff @ ones) / (ideal_matrix(ph, bm.W_int) @ ones)
                bm.M_eff = bm.M_eff / a[:, None]
        res = evaluate(chip, hw, p, sequential_schedule(wl), xs, alpha_mode="none", record_errors=False)
        return A_SW - res.accuracy(ys)

    print("\nB  floor (search pp), rows 128: uncalibrated -> per-column calibrated, chip seeds 0 / 1 / 2")
    for enc in ["offset_digital", "offset_unit"]:
        for perr, name in [(None, "wire R only"), ("RRAMWan", "prog error + wire R")]:
            ph = ArrayPhysics(encoding=enc, programming_error=perr)
            seeds = (0,) if perr is None else (0, 1, 2)
            unc = [floor(ph, s) for s in seeds]
            cal = [floor(ph, s, calibrate=True) for s in seeds]
            print(f"   {enc:15s} {name:20s} " + " / ".join(f"{u:5.2f}" for u in unc)
                  + "  ->  " + " / ".join(f"{c:5.2f}" for c in cal) + f"   (mean {np.mean(cal):.2f})")

    print("\nC  floor vs wire R per cell segment, offset_digital, no programming error, uncalibrated")
    g_mid = (ArrayPhysics().g_min + ArrayPhysics().g_max) / 2
    for rp in [0.03, 0.1, 0.3, 1.0]:
        ph = ArrayPhysics(encoding="offset_digital", programming_error=None, rp_row=rp, rp_col=rp)
        print(f"   rp = {rp:4.2f} ohm: sqrt(r g_mid) * N = {np.sqrt(rp * g_mid) * 128:.3f}, loss {floor(ph):6.2f} pp")


if __name__ == "__main__":
    main()
