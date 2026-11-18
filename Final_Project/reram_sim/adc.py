"""Fixed-reference ADC quantizer (round to nearest, clip at full scale)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ADC:
    bits: int
    full_scale: float  # largest representable |input|, in the input's units
    signed: bool = True

    @property
    def max_code(self) -> int:
        return 2 ** (self.bits - 1) - 1 if self.signed else 2**self.bits - 1

    @property
    def lsb(self) -> float:
        return self.full_scale / self.max_code

    def codes(self, x: np.ndarray) -> np.ndarray:
        lo = -self.max_code if self.signed else 0
        return np.clip(np.rint(np.asarray(x) / self.lsb), lo, self.max_code).astype(np.int64)

    def value(self, codes: np.ndarray) -> np.ndarray:
        return np.asarray(codes, dtype=float) * self.lsb

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Quantize and return the reconstructed value (codes * lsb)."""
        return self.value(self.codes(x))
