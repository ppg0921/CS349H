"""Ideal arrays (no programming error): ADC-bits floor for differential vs digital-offset encoding,
multi-level vs bit-serial inputs, at alpha = 1; plus bit-serial sensitivity to a uniform drop."""
import sys, numpy as np
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from reram_sim.adc import ADC
from reram_sim.physics import ArrayPhysics
from reram_sim.qmlp import QuantMLP, accuracy, load_data
from reram_sim.workload import partition_mlp
from reram_sim.evaluator import layer_inputs_software

qm, d = QuantMLP.load(), load_data()
phys = ArrayPhysics()
wl = partition_mlp(qm.dims, phys.rows, phys.cols)
xs, ys = qm.quantize_input(d["x_search"]), d["y_search"]
A_SW = accuracy(qm.forward_codes(xs), ys)
OFF = phys.w_max + phys.g_min / ((phys.g_max - phys.g_min) / (2 * phys.w_max))
calib = layer_inputs_software(qm, qm.quantize_input(d["x_calib"]))  # x_norm per layer

def stored(W, enc):
    return W if enc == "diff" else W + OFF

def make_adcs(enc, serial, bits):
    adcs = {}
    for b in wl.blocks:
        (i0, i1), (o0, o1) = b.in_range, b.out_range
        W = stored(qm.W_int[b.layer][o0:o1, i0:i1], enc)
        c = np.rint(calib[b.layer][:, i0:i1] * qm.code_max).astype(np.int64)
        if serial:
            y = np.concatenate([((c >> k) & 1) @ W.T for k in range(4)])
        else:
            y = (c / qm.code_max) @ W.T
        fs = float(np.percentile(np.abs(y), 99.9))
        adcs[b.id] = ADC(bits, max(fs, 1e-9), signed=(enc == "diff"))
    return adcs

def forward(enc, serial, adcs, alpha_planes=(1, 1, 1, 1)):
    codes = xs
    for l in range(qm.n_layers):
        acc = np.zeros((codes.shape[0], qm.dims[l + 1]))
        for b in wl.blocks:
            if b.layer != l: continue
            (i0, i1), (o0, o1) = b.in_range, b.out_range
            W = stored(qm.W_int[l][o0:o1, i0:i1], enc)
            c = codes[:, i0:i1]
            if serial:
                y = 0
                for k in range(4):
                    xk = (c >> k) & 1
                    yk = adcs[b.id](alpha_planes[k] * (xk @ W.T))
                    if enc != "diff": yk = yk - OFF * xk.sum(1, keepdims=True)
                    y = y + (2 ** k) * yk
                y = y / qm.code_max
            else:
                xn = c / qm.code_max
                y = adcs[b.id](alpha_planes[0] * (xn @ W.T))
                if enc != "diff": y = y - OFF * xn.sum(1, keepdims=True)
            acc[:, o0:o1] += y
        h = qm.out_scale(l) * acc + qm.bias[l]
        codes = h if l == qm.n_layers - 1 else qm.requantize(l, h)
    return A_SW - accuracy(codes, ys)

print(f"A_SW = {A_SW:.2f}%.  Loss (pp) at alpha=1, ideal arrays, fixed ADC per block (99.9th pct range)")
print(f"{'ADC bits':>8} {'diff/multi':>11} {'diff/serial':>12} {'offset/multi':>13} {'offset/serial':>14}")
for bits in [6, 8, 10, 12]:
    row = [forward(e, s, make_adcs(e, s, bits)) for e, s in
           [("diff", False), ("diff", True), ("offset", False), ("offset", True)]]
    print(f"{bits:8d} " + " ".join(f"{v:>{w}.2f}" for v, w in zip(row, [11, 12, 13, 14])))

print("\nbit-serial, 10-bit ADC: loss (pp) when only one plane's alpha drops by 2%")
for enc in ["diff", "offset"]:
    adcs = make_adcs(enc, True, 10)
    cells = []
    for k in range(4):
        ap = [1, 1, 1, 1]; ap[k] = 0.98
        cells.append(f"b{k}: {forward(enc, True, adcs, ap):5.2f}")
    print(f"{enc:7s}", "  ".join(cells))
