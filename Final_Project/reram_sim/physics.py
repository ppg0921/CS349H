"""Array physics configuration and the conductance encoding of a weight block.

Encodings of signed integer weights w in [-w_max, w_max] (w_max = 7 for 4 bits):

  differential   (default; Steps 1-4) a column pair per weight inside one array:
                 G+ = G_min + max(w, 0) * dG, G- = G_min + max(-w, 0) * dG with
                 dG = (G_max - G_min) / w_max; 8 levels per device. A rail drop
                 scales G+ and G- currents together, so it is a pure gain.
  offset_digital one column per weight storing w + w_max:
                 G = G_min + (w + w_max) * dG with dG = (G_max - G_min) / (2 w_max);
                 15 levels per device. In weight units the column computes
                 sum_r x_r (w_r + c) with c = w_max + G_min / dG; the offset
                 c * sum_r x_r is computed digitally from the input bits and
                 subtracted after the ADC (CrossSim's DIGITAL_OFFSET). A rail
                 drop scales the analog part only, so its error is
                 (alpha - 1) * (signal + offset): amplified.
  offset_unit    as offset_digital, plus one zero-point ("unit") column per
                 array whose cells all store w = 0; its digitized output is
                 subtracted from every column (CrossSim's
                 UNIT_COLUMN_SUBTRACTION). It sees the same rail as the array, so
                 a rail drop is again a gain. The unit column is an extra
                 physical column: a 128-row array with 128 outputs is 128 x 129.

Inputs: unsigned codes in [0, 2^input_bits - 1]. Multi-level reads drive row r
at (code_r / code_max) * v_local; bit-serial reads (workload.Read.plane) drive
it at bit_b(code_r) * v_local. Either way the DAC swing follows the local rail.

Headroom (g_top). By default the 15 (offset) / 8 (differential) levels span
the device range [G_min, G_max]. With g_top < G_max they span [G_min, g_top]
instead, so dG shrinks and the conductances between g_top and G_max are left
free for IR-drop pre-distortion to boost far cells (backends.predistort).
G_max stays the device limit. CrossSim is still configured with the device
range; backends.to_crosssim converts our weight units to CrossSim's.

Units of an array read: y = M_eff @ x with x = code / code_max (multi-level)
or x = bit (bit-serial), in "weight units". For the offset encodings M_eff is
the analog matrix including the offset (ideal: W + c; row 0 is the unit column
for offset_unit). The physical column current is y * dG * v_rail.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

ENCODINGS = ("differential", "offset_digital", "offset_unit")


@dataclass(frozen=True)
class ArrayPhysics:
    rows: int = 128  # physical rows per array
    cols: int = 128  # physical weight columns per array (unit column not included)
    g_min: float = 1e-6  # siemens
    g_max: float = 39e-6  # siemens; device limit (CrossSim's RRAMWan model allows <= 39.26 uS)
    g_top: float | None = None  # siemens; top of the weight mapping (None: g_max), see Headroom
    v_read: float = 0.2  # DAC full-scale = nominal rail (volts)
    weight_bits: int = 4  # signed
    input_bits: int = 4  # unsigned
    # within-array effects (CrossSim backend)
    programming_error: str | None = "RRAMWan"  # CrossSim device model or None
    rp_row: float = 1.0  # ohms per cell segment of row wire (0 disables)
    rp_col: float = 1.0  # ohms per cell segment of column wire
    pad_to_array: bool = True  # simulate the full physical array, unused cells at G_min
    encoding: str = "differential"

    def __post_init__(self):
        if self.encoding not in ENCODINGS:
            raise ValueError(f"encoding must be one of {ENCODINGS}")
        if self.g_top is not None and not self.g_min < self.g_top <= self.g_max:
            raise ValueError("need g_min < g_top <= g_max")

    @property
    def w_max(self) -> int:
        return 2 ** (self.weight_bits - 1) - 1

    @property
    def code_max(self) -> int:
        return 2**self.input_bits - 1

    @property
    def is_offset(self) -> bool:
        return self.encoding != "differential"

    @property
    def cols_per_output(self) -> int:
        return 1 if self.is_offset else 2

    @property
    def extra_cols(self) -> int:
        """Physical columns beyond the weight columns (the unit column)."""
        return 1 if self.encoding == "offset_unit" else 0

    @property
    def physical_cols(self) -> int:
        return self.cols + self.extra_cols

    @property
    def outputs_per_array(self) -> int:
        return self.cols // self.cols_per_output

    @property
    def g_map_max(self) -> float:
        """Conductance of the largest stored level (g_top, or g_max without headroom)."""
        return self.g_max if self.g_top is None else self.g_top

    @property
    def levels(self) -> int:
        return 2 * self.w_max if self.is_offset else self.w_max

    @property
    def dG(self) -> float:
        """Conductance per weight unit."""
        return (self.g_map_max - self.g_min) / self.levels

    @property
    def map_scale(self) -> float:
        """dG relative to a mapping that spans the whole device range (1 without headroom)."""
        return (self.g_map_max - self.g_min) / (self.g_max - self.g_min)

    @property
    def programmable_range(self) -> tuple[float, float]:
        """Values (weight units) a cell can hold: G_min .. G_max of the device."""
        if self.is_offset:
            return -float(self.w_max), -self.w_max + 2 * self.w_max / self.map_scale
        return -self.w_max / self.map_scale, self.w_max / self.map_scale

    @property
    def offset_units(self) -> float:
        """c: weight-unit value of a stored zero weight (0 for differential)."""
        return self.w_max + self.g_min / self.dG if self.is_offset else 0.0

    @property
    def current_per_unit(self) -> float:
        """Amperes of (differential or analog) column current per weight unit at v_nom."""
        return self.dG * self.v_read

    @property
    def parasitics(self) -> bool:
        return self.rp_row > 0 or self.rp_col > 0

    def key(self) -> str:
        d = asdict(self)
        if d["g_top"] is None:  # keeps the cache keys of configurations without headroom
            del d["g_top"]
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def padded_shape(phys: ArrayPhysics, n_out: int, n_in: int) -> tuple[int, int]:
    """(logical weight outputs, rows) simulated for a block of n_out x n_in weights."""
    if phys.pad_to_array:
        return phys.outputs_per_array, phys.rows
    return n_out, n_in


def pad_weights(phys: ArrayPhysics, W: np.ndarray) -> np.ndarray:
    """Weights as programmed into the simulated array, (outputs, rows).

    Unused cells sit at G_min: weight 0 for differential pairs, weight -w_max
    for the offset encodings. For offset_unit, row 0 is the unit column
    (every cell stores w = 0) followed by the block's outputs.
    """
    n_out, n_in = W.shape
    po, pi = padded_shape(phys, n_out, n_in)
    if n_out > po or n_in > pi:
        raise ValueError(f"block {W.shape} does not fit array {pi} rows x {po} outputs")
    fill = -float(phys.w_max) if phys.is_offset else 0.0
    out = np.full((po, pi), fill)
    out[:n_out, :n_in] = W
    if phys.encoding == "offset_unit":
        out = np.vstack([np.zeros((1, pi)), out])
    return out


def to_crosssim(phys: ArrayPhysics, P: np.ndarray) -> np.ndarray:
    """Our weight-unit cell values -> CrossSim's, whose +/-w_max span the device range."""
    s = phys.map_scale
    if phys.is_offset:
        return -phys.w_max + s * (np.asarray(P, dtype=float) + phys.w_max)
    return s * np.asarray(P, dtype=float)


def output_rows(phys: ArrayPhysics, n_out: int) -> slice:
    """Rows of an (analog) effective matrix that belong to the block's outputs."""
    first = 1 if phys.encoding == "offset_unit" else 0
    return slice(first, first + n_out)


def cell_conductances(phys: ArrayPhysics, W_int: np.ndarray) -> np.ndarray:
    """Target conductance of every simulated cell, (physical columns, rows)."""
    Wp = pad_weights(phys, W_int)
    if phys.is_offset:
        return phys.g_min + (Wp + phys.w_max) * phys.dG
    g_pos = phys.g_min + np.maximum(Wp, 0) * phys.dG
    g_neg = phys.g_min + np.maximum(-Wp, 0) * phys.dG
    return np.vstack([g_pos, g_neg])


def row_load_conductance(phys: ArrayPhysics, W_int: np.ndarray) -> np.ndarray:
    """Sum over all physical columns of the target conductances on each row.

    The nominal rail current of a read is sum_r v_r * g_row[r]: every device on
    an active row draws current (both devices of a differential pair, the unit
    column, unused columns at G_min). Programming error averages out over a row
    and is ignored here.
    """
    return cell_conductances(phys, W_int).sum(axis=0)  # (rows,)
