"""Toy current-mode arrays and the two-block fixture from plan Steps 2-3.

Toy array model: nonnegative conductances G[out, in], nonnegative row
voltages, columns held at a zero reference. Column currents are G @ v_rows and
the rail load is their sum. A read at array i scales its nominal DAC output
voltages by alpha_i = v_local[i] / v_nom before the array computation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .adc import ADC
from .hardware import Hardware, branched_chain
from .supply import rail
from .workload import Block, Placement, Read, Schedule, Workload, check


@dataclass
class ToyBlock:
    G: np.ndarray  # (out, in) siemens
    v_rows: np.ndarray  # (in,) nominal DAC output voltages

    def column_currents(self, alpha: float = 1.0) -> np.ndarray:
        return self.G @ (alpha * self.v_rows)

    @property
    def i_load_nominal(self) -> float:
        return float(self.column_currents().sum())


@dataclass
class ToyReadResult:
    read: int
    block: int
    array: int
    slot: int
    v_local: float
    alpha: float
    i_cols: np.ndarray  # pre-ADC column currents
    i_cols_nominal: np.ndarray  # same read with the rail at v_nom
    codes: np.ndarray
    codes_nominal: np.ndarray
    warn: bool
    invalid: bool

    @property
    def rel_current_error(self) -> float:
        """Max over columns of |I - I_nom| / I_nom (pre-ADC)."""
        nz = self.i_cols_nominal != 0
        return float(np.max(np.abs(self.i_cols[nz] / self.i_cols_nominal[nz] - 1)))


def run_toy(
    hw: Hardware,
    wl: Workload,
    p: Placement,
    s: Schedule,
    data: dict[int, ToyBlock],
    adc: ADC,
    mode: str = "first_order",
) -> list[ToyReadResult]:
    check(hw, wl, p, s)
    out = []
    for t, slot in enumerate(s.slots):
        i_nom = np.zeros(hw.n_arrays)
        for rid in slot:
            b = wl.reads[rid].block
            i_nom[p[b]] += data[b].i_load_nominal
        rr = rail(hw.R, i_nom, hw.v_nom, mode, warn_frac=hw.warn_drop_frac,
                  invalid_frac=hw.invalid_drop_frac)
        for rid in slot:
            b = wl.reads[rid].block
            a = p[b]
            alpha = float(rr.alpha[a])
            i_cols = data[b].column_currents(alpha)
            i_cols_nom = data[b].column_currents(1.0)
            out.append(
                ToyReadResult(
                    read=rid, block=b, array=a, slot=t,
                    v_local=float(rr.v_local[a]), alpha=alpha,
                    i_cols=i_cols, i_cols_nominal=i_cols_nom,
                    codes=adc.codes(i_cols), codes_nominal=adc.codes(i_cols_nom),
                    warn=bool(rr.warn[a]), invalid=bool(rr.invalid[a]),
                )
            )
    return out


# --------------------------------------------------------------------------
# Two-block fixture
# --------------------------------------------------------------------------

FIXTURE_CURRENT_ERROR_LIMIT = 0.008  # synthetic 0.8 % per-read limit
# 10-bit unsigned ADC with a 0.125 uA LSB: nominal 100 uA -> code 800, and the
# three fixture cases land well away from rounding boundaries.
FIXTURE_ADC = ADC(bits=10, full_scale=1023 * 0.125e-6, signed=False)


def fixture_hardware(r_trunk: float = 1.0, r_branch: float = 4.0, v_nom: float = 0.2) -> Hardware:
    """Four array locations, two per branch, no tap resistance."""
    return branched_chain(
        n_branches=2, arrays_per_branch=2, r_trunk=r_trunk, r_branch=r_branch,
        r_tap=0.0, rows=2, cols=2, v_nom=v_nom,
    )


def fixture_workload() -> Workload:
    blocks = [Block(i, 0, (0, 2), (2 * i, 2 * i + 2), 2, 2, f"B{i}") for i in range(2)]
    return Workload(blocks, [Read(0, 0), Read(1, 1)])  # independent reads


def fixture_data(g: float = 250e-6, v_row: float = 0.2) -> dict[int, ToyBlock]:
    return {b: ToyBlock(np.full((2, 2), g), np.full(2, v_row)) for b in range(2)}


def fixture_cases() -> dict[str, tuple[Placement, Schedule]]:
    """The three fixture configurations: sequential, same branch, different branch."""
    return {
        "sequential": ({0: 0, 1: 1}, Schedule([[0], [1]])),
        "concurrent_same_branch": ({0: 0, 1: 1}, Schedule([[0, 1]])),
        "concurrent_diff_branch": ({0: 0, 1: 2}, Schedule([[0, 1]])),
    }


def fixture_feasible(results: list[ToyReadResult], limit: float = FIXTURE_CURRENT_ERROR_LIMIT) -> bool:
    return all(r.rel_current_error <= limit for r in results)
