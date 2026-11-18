"""Diagnostics: (1) what makes a uniform drop hurt; (2) offset-encoding sensitivity; (3) bit-plane currents."""
import sys, numpy as np
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reram_sim.evaluator import build_chip
from reram_sim.physics import ArrayPhysics
from reram_sim.qmlp import QuantMLP, accuracy, load_data
from reram_sim.workload import partition_mlp

qm, d = QuantMLP.load(), load_data()
phys = ArrayPhysics()
wl = partition_mlp(qm.dims, phys.rows, phys.cols)
chip = build_chip(qm, wl, phys, d["x_calib"], chip_seed=0)
xs, ys = qm.quantize_input(d["x_search"]), d["y_search"]
A_SW = accuracy(qm.forward_codes(xs), ys)

def forward(alphas, use_M=True, ideal_adc=False, scale_bias=False, encoding="diff"):
    """alphas: per-layer uniform alpha. encoding 'diff' (pure gain) or 'digital_offset'."""
    x = xs / qm.code_max
    for l in range(qm.n_layers):
        a = alphas[l]
        acc = np.zeros((x.shape[0], qm.dims[l + 1]))
        for bm in chip.blocks:
            if bm.block.layer != l: continue
            (i0, i1), (o0, o1) = bm.block.in_range, bm.block.out_range
            xb = x[:, i0:i1]
            M = bm.M_eff if use_M else bm.W_int
            if encoding == "diff":
                y = a * (xb @ M.T)
            else:  # offset mapping: stored w + w_max + g0 (G_min in weight units); offset removed digitally (not scaled by alpha)
                off = phys.w_max + phys.g_min / ((phys.g_max - phys.g_min) / (2 * phys.w_max))
                y = a * (xb @ (M + off).T) - off * xb.sum(1, keepdims=True)
            acc[:, o0:o1] += y if ideal_adc else bm.adc(y)
        h = qm.out_scale(l) * acc + qm.bias[l] * (a if scale_bias else 1.0)
        x = h if l == qm.n_layers - 1 else qm.requantize(l, h) / qm.code_max
    return A_SW - accuracy(x, ys)

print(f"A_SW search = {A_SW:.2f}%")
print("\n(1) uniform alpha on BOTH layers, real chip (seed 0), loss pp")
print(f"{'drop%':>6} {'full':>6} {'idealADC':>9} {'+bias scaled':>13} {'L0 only':>8}")
for drop in [0, 1, 3, 5, 10, 15, 23, 30]:
    a = 1 - drop / 100
    print(f"{drop:6d} {forward([a, a]):6.2f} {forward([a, a], ideal_adc=True):9.2f} "
          f"{forward([a, a], ideal_adc=True, scale_bias=True):13.2f} {forward([a, 1.0]):8.2f}")

print("\n(2) encoding comparison, ideal arrays (no programming error / wire R), ideal ADC, uniform alpha both layers")
print(f"{'drop%':>6} {'differential':>13} {'digital offset':>15}")
for drop in [0, 0.1, 0.3, 1, 2, 3, 5]:
    a = 1 - drop / 100
    print(f"{drop:6.1f} {forward([a, a], use_M=False, ideal_adc=True):13.2f} "
          f"{forward([a, a], use_M=False, ideal_adc=True, encoding='digital_offset'):15.2f}")

# amplification factor: rms of the alpha-scaled offset part vs rms of signal, layer 0
x0 = xs / qm.code_max
off = phys.w_max + phys.g_min / ((phys.g_max - phys.g_min) / (2 * phys.w_max))
ratios = []
for bm in chip.blocks:
    if bm.block.layer: continue
    (i0, i1), _ = bm.block.in_range, bm.block.out_range
    xb = x0[:, i0:i1]
    sig = xb @ bm.W_int.T
    tot = xb @ (bm.W_int + off).T
    if np.sqrt((sig**2).mean()) > 0: ratios.append(np.sqrt((tot**2).mean()) / np.sqrt((sig**2).mean()))
print(f"\nlayer-0 amplification |analog total| / |signal| (rms), digital offset: median {np.median(ratios):.1f}, range {min(ratios):.1f}-{max(ratios):.1f}")

print("\n(3) bit-serial: nominal rail current per layer-0 block, mA (mean over images, full blocks)")
cur_ml, cur_b = [], []
for bm in chip.blocks:
    if bm.block.layer or bm.block.in_range[1] - bm.block.in_range[0] < 128: continue
    (i0, i1), _ = bm.block.in_range, bm.block.out_range
    c = xs[:, i0:i1]
    cur_ml.append(phys.v_read * (c / qm.code_max) @ bm.g_row)
    cur_b.append([phys.v_read * ((c >> b) & 1) @ bm.g_row for b in range(4)])
cur_ml, cur_b = np.array(cur_ml), np.array(cur_b)  # (blk, N), (blk, 4, N)
print("multi-level read:", f"{1e3 * cur_ml.mean():.2f}")
print("bit planes b0..b3:", " ".join(f"{1e3 * cur_b[:, b].mean():.2f}" for b in range(4)))
spread = (cur_b.max(1) - cur_b.min(1)) / cur_b.mean(1).clip(1e-12)
print(f"per block+image, (max-min)/mean current across the 4 planes: median {np.median(spread):.2f}")
