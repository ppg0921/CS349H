"""Quantized MLP: exported integer model, data splits, and the software reference.

Layer l computes h_l = w_scale[l] * in_scale[l] * (W_int[l] @ x_norm) + b[l]
with x_norm = code / code_max. in_scale[0] = 1 (pixels in [0, 1]); for later
layers in_scale[l] = act_clip[l-1], the clip of the 4-bit ReLU activation that
feeds them. Hidden activations are re-quantized with
code = clip(round(relu(h) / act_clip * code_max), 0, code_max).
A_SW is the accuracy of this integer pipeline with exact partial sums.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_NPZ = os.path.join(ROOT, "data", "fashion_mnist.npz")
MODEL_NPZ = os.path.join(ROOT, "results", "model", "qmlp_784_128_10.npz")
N_SEARCH = 2000  # first 2000 test images: search set; the remaining 8000: test set
# (the mapper comparison uses load_data(n_search=5000): 5000 / 5000, decided 2026-11-16)
N_CALIB = 5000  # training images used to set fixed ADC ranges


@dataclass
class QuantMLP:
    W_int: list[np.ndarray]  # (out, in) integers in [-w_max, w_max]
    w_scale: list[float]
    bias: list[np.ndarray]
    act_clip: list[float]  # one per hidden layer
    weight_bits: int = 4
    input_bits: int = 4

    @property
    def n_layers(self) -> int:
        return len(self.W_int)

    @property
    def code_max(self) -> int:
        return 2**self.input_bits - 1

    @property
    def dims(self) -> list[int]:
        return [self.W_int[0].shape[1]] + [W.shape[0] for W in self.W_int]

    def in_scale(self, layer: int) -> float:
        return 1.0 if layer == 0 else self.act_clip[layer - 1]

    def out_scale(self, layer: int) -> float:
        """Multiplier from weight units (W_int @ x_norm) to real pre-activation."""
        return self.w_scale[layer] * self.in_scale(layer)

    def quantize_input(self, x: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(x * self.code_max), 0, self.code_max).astype(np.int64)

    def requantize(self, layer: int, h: np.ndarray) -> np.ndarray:
        """Codes of the ReLU activation produced by hidden layer `layer`."""
        clip = self.act_clip[layer]
        return np.clip(np.rint(np.maximum(h, 0) / clip * self.code_max), 0, self.code_max).astype(np.int64)

    def finish_layer(self, layer: int, y_weight_units: np.ndarray) -> np.ndarray:
        """Digital post-processing: scale, bias, and (hidden) requantization."""
        h = self.out_scale(layer) * y_weight_units + self.bias[layer]
        return h if layer == self.n_layers - 1 else self.requantize(layer, h)

    def forward_codes(self, x_codes: np.ndarray) -> np.ndarray:
        """Software reference with exact integer partial sums; returns logits."""
        codes = x_codes
        for l in range(self.n_layers):
            y = (codes @ self.W_int[l].T.astype(np.int64)) / self.code_max
            codes = self.finish_layer(l, y)
        return codes

    def save(self, path: str = MODEL_NPZ) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        arrs = {f"W{l}": W for l, W in enumerate(self.W_int)}
        arrs.update({f"b{l}": b for l, b in enumerate(self.bias)})
        np.savez(path, w_scale=np.array(self.w_scale), act_clip=np.array(self.act_clip),
                 bits=np.array([self.weight_bits, self.input_bits]), **arrs)

    @classmethod
    def load(cls, path: str = MODEL_NPZ) -> "QuantMLP":
        d = np.load(path)
        n = len(d["w_scale"])
        return cls(
            W_int=[d[f"W{l}"].astype(float) for l in range(n)],
            w_scale=[float(s) for s in d["w_scale"]],
            bias=[d[f"b{l}"] for l in range(n)],
            act_clip=[float(c) for c in d["act_clip"]],
            weight_bits=int(d["bits"][0]),
            input_bits=int(d["bits"][1]),
        )


def load_data(path: str = DATA_NPZ, n_search: int = N_SEARCH) -> dict[str, np.ndarray]:
    """x_* in [0, 1] with shape (N, 784); y_* integer labels. The first
    n_search test images are the search set, the rest the test set."""
    d = np.load(path)
    return {
        "x_train": d["x_train"], "y_train": d["y_train"],
        "x_search": d["x_test"][:n_search], "y_search": d["y_test"][:n_search],
        "x_test": d["x_test"][n_search:], "y_test": d["y_test"][n_search:],
        "x_calib": d["x_train"][:N_CALIB],
    }


def accuracy(logits: np.ndarray, y: np.ndarray) -> float:
    """Percent correct."""
    return 100.0 * float(np.mean(np.argmax(logits, axis=1) == y))
