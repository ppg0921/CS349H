"""Train the 4-bit QAT MLP (784-128-10) on Fashion-MNIST and export integers.

Weights: symmetric 4-bit with a learned per-layer step (LSQ-style, STE).
Inputs: pixels quantized to 4-bit unsigned codes.
Hidden activations: ReLU clipped at a learned value (PACT-style), 4-bit codes.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reram_sim.qmlp import DATA_NPZ, MODEL_NPZ, QuantMLP, accuracy, load_data  # noqa: E402

DIMS = [784, 128, 10]
W_MAX, CODE_MAX = 7, 15


def round_ste(x):
    return (torch.round(x) - x).detach() + x


class QATMLP(nn.Module):
    def __init__(self, dims=DIMS):
        super().__init__()
        self.fcs = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.log_step = nn.ParameterList(
            nn.Parameter(torch.log(fc.weight.detach().abs().max() / W_MAX)) for fc in self.fcs
        )
        self.clip = nn.ParameterList(nn.Parameter(torch.tensor(4.0)) for _ in dims[1:-1])

    def qweight(self, l):
        s = self.log_step[l].exp()
        return s * torch.clamp(round_ste(self.fcs[l].weight / s), -W_MAX, W_MAX), s

    def forward(self, x):
        x = round_ste(x.clamp(0, 1) * CODE_MAX) / CODE_MAX
        for l, fc in enumerate(self.fcs):
            w, _ = self.qweight(l)
            h = F.linear(x, w, fc.bias)
            if l < len(self.fcs) - 1:
                c = self.clip[l]
                a = torch.minimum(F.relu(h), c)
                x = c * round_ste(a / c * CODE_MAX) / CODE_MAX
            else:
                x = h
        return x

    def export(self) -> QuantMLP:
        W_int, w_scale = [], []
        with torch.no_grad():
            for l, fc in enumerate(self.fcs):
                s = self.log_step[l].exp()
                W_int.append(torch.clamp(torch.round(fc.weight / s), -W_MAX, W_MAX).numpy().astype(float))
                w_scale.append(float(s))
        return QuantMLP(
            W_int=W_int, w_scale=w_scale,
            bias=[fc.bias.detach().numpy().astype(float) for fc in self.fcs],
            act_clip=[float(c) for c in self.clip],
        )


def download():
    from torchvision.datasets import FashionMNIST

    root = os.path.join(os.path.dirname(DATA_NPZ), "raw")
    tr = FashionMNIST(root, train=True, download=True)
    te = FashionMNIST(root, train=False, download=True)
    np.savez_compressed(
        DATA_NPZ,
        x_train=(tr.data.numpy().reshape(-1, 784) / 255.0).astype(np.float64),
        y_train=tr.targets.numpy(),
        x_test=(te.data.numpy().reshape(-1, 784) / 255.0).astype(np.float64),
        y_test=te.targets.numpy(),
    )


def main(epochs: int = 30, seed: int = 0):
    if not os.path.exists(DATA_NPZ):
        download()
    torch.manual_seed(seed)
    d = load_data()
    xtr = torch.tensor(d["x_train"], dtype=torch.float32)
    ytr = torch.tensor(d["y_train"], dtype=torch.long)
    model = QATMLP()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 256):
            idx = perm[i:i + 256]
            loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if ep % 5 == 4 or ep == epochs - 1:
            qm = model.export()
            acc = accuracy(qm.forward_codes(qm.quantize_input(d["x_search"])), d["y_search"])
            print(f"epoch {ep + 1}: loss {loss.item():.3f}  integer-model search acc {acc:.2f}%")
    qm = model.export()
    qm.save(MODEL_NPZ)
    with torch.no_grad():
        acc_torch = accuracy(model(torch.tensor(d["x_test"], dtype=torch.float32)).numpy(), d["y_test"])
    for split in ("search", "test"):
        acc = accuracy(qm.forward_codes(qm.quantize_input(d[f"x_{split}"])), d[f"y_{split}"])
        print(f"A_SW ({split}, integer pipeline): {acc:.2f}%")
    print(f"torch fake-quant test acc: {acc_torch:.2f}%  (should match the integer pipeline)")
    print("w_scale", qm.w_scale, "act_clip", qm.act_clip)
    for l, W in enumerate(qm.W_int):
        vals, counts = np.unique(W, return_counts=True)
        print(f"layer {l} weight histogram:", dict(zip(vals.astype(int).tolist(), counts.tolist())))


if __name__ == "__main__":
    main()
