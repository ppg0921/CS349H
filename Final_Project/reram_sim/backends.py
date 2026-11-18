"""Array backends: an ideal NumPy model and CrossSim (pinned commit).

Both expose a block's analog read as y = M_eff @ x (see physics.py for units).

CrossSim path. Each block is programmed into its own CrossSim AnalogCore,
CrossSim's DAC and ADC disabled so our fixed quantizers apply. Wire resistance
inside the array and programming error are simulated by CrossSim.
  differential   balanced one-sided core, interleaved +/- columns (column
                 pairs in one array)
  offset_*       offset core with DIGITAL_OFFSET. CrossSim returns
                 analog - c * sum(x); since that subtraction is exact digital
                 arithmetic, the analog matrix is the returned matrix + c. For
                 offset_unit the unit column is programmed explicitly as an
                 extra column of zero weights (row 0 of M_eff), and its
                 subtraction is done by the evaluator after the ADC, exactly
                 like CrossSim's UNIT_COLUMN_SUBTRACTION but with our ADC.

Effective-matrix extraction. With ohmic cells, linear wire resistance, ideal
row drivers and virtual-ground columns, a programmed array is a linear
circuit, so its output is y = M_eff @ x for one fixed matrix M_eff. Reading
the n_in unit vectors gives M_eff column by column (one batched CrossSim call).
Every later read, at any input and any rail scale alpha, is then
alpha * M_eff @ x without re-running CrossSim. This holds while the array is
linear and its state is frozen: it would NOT hold with nonlinear cell I-V,
per-read random noise inside the array, or input-dependent DAC error.
`validate_effective_matrix` checks it against direct CrossSim reads.

IR-drop pre-distortion (`predistort`). Wire resistance makes far cells
deliver less current than their stored conductance implies. Following the
established remedy (Liu et al., ICCAD 2014, "recall compensation"; Hu et al.,
DAC 2016, Dot-Product Engine conversion), the programmed values are chosen so
that the array's effective matrix, measured one row at a time, matches the
ideal matrix: P <- P + (T - M_eff(P)) / a, iterated with CrossSim (wire
resistance on, ideal devices), where a is each cell's current attenuation.
Cells that would need more than G_max (or less than G_min) are clipped; a
mapping top g_top < G_max (physics.py, Headroom) leaves room to boost. The
result is then programmed with the chip's programming error, as a chip would
write-verify the converted targets. Pre-distortion is solved once at the
nominal rail; a rail drop still scales the whole analog current.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, replace

import numpy as np

from .physics import ArrayPhysics, output_rows, pad_weights, to_crosssim

CROSSSIM_COMMIT = "b1f4755188ea7b38a71f61075cff7045ab6b589f"
# CrossSim's default parasitic-solver threshold (1e-3, absolute, normalized
# volts; 100 iterations) stops unit-vector probes early because their wire
# drops are tiny, leaving M_eff ~0.7 % off the converged circuit. At 1e-10 the
# extracted M_eff reproduces fully converged direct reads to ~1e-9.
SOLVER_TOL = 1e-10
SOLVER_MAX_ITERS = 5000
PARAMS_VERSION = "fixed-weight-range"  # bump when crosssim_params changes array behaviour
PREDISTORT_VERSION = "clip-v1"  # bump when the pre-distortion algorithm changes
PREDISTORT_TOL = 1e-3  # weight units (a level is 1 unit): max error on cells not clipped
PREDISTORT_MAX_ITERS = 25
_CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache")


def crosssim_params(phys: ArrayPhysics, n_out: int, n_in: int):
    from simulator import CrossSimParameters
    from simulator.parameters.core_parameters import BalancedCoreStyle, CoreStyle, OffsetCoreStyle

    p = CrossSimParameters()
    if phys.is_offset:
        p.core.style = CoreStyle.OFFSET
        p.core.offset.style = OffsetCoreStyle.DIGITAL_OFFSET
    else:
        p.core.style = CoreStyle.BALANCED
        p.core.balanced.style = BalancedCoreStyle.ONE_SIDED
        p.core.balanced.interleaved_posneg = True
    p.core.rows_max = n_in
    p.core.cols_max = n_out
    p.core.mapping.weights.min = -float(phys.w_max)
    p.core.mapping.weights.max = float(phys.w_max)
    # CrossSim's default weights.percentile = 1.0 derives the range from each
    # block's own max |w|, which would stretch the conductances of a block
    # without a +/-w_max entry; use the fixed encoding range instead.
    p.core.mapping.weights.percentile = None
    p.core.mapping.inputs.mvm.min = 0.0
    p.core.mapping.inputs.mvm.max = 1.0
    p.xbar.device.Rmin = 1.0 / phys.g_max
    p.xbar.device.Rmax = 1.0 / phys.g_min
    p.xbar.device.Vread = phys.v_read
    p.xbar.adc.mvm.bits = 0  # our fixed-reference ADC is applied outside
    p.xbar.dac.mvm.bits = 0  # inputs arrive already quantized
    if phys.programming_error:
        p.xbar.device.programming_error.enable = True
        p.xbar.device.programming_error.model = phys.programming_error
    if phys.parasitics:
        par = p.xbar.array.parasitics
        par.enable = True
        par.Rp_row = phys.rp_row
        par.Rp_col = phys.rp_col
        # supply resistance up to the driver is modelled externally (supply.py);
        # keep CrossSim's terminal resistances at 0 so it is counted once
        par.Rp_row_terminal = 0.0
        par.Rp_col_terminal = 0.0
        par.current_from_input = True
    p.simulation.Verr_th_mvm = SOLVER_TOL
    p.simulation.Niters_max_parasitics = SOLVER_MAX_ITERS
    p.simulation.hide_convergence_msg = True
    return p


class CrossSimBlock:
    """One weight block programmed into a CrossSim array, with a rail hook.

    `rail_alpha` scales the row voltages seen by the array (plan Step 3.3); the
    ADC is outside, so its reference and the output scaling are unaffected.
    Differential: the DAC output is scaled after conversion. Offset: the
    vector entering the inner core's analog computation is scaled, so the
    digital offset (computed from the unscaled input codes, as on a chip) is
    not.
    """

    def __init__(self, phys: ArrayPhysics, W_int: np.ndarray, seed: int, programmed: np.ndarray | None = None):
        """`programmed`: values written to the array (weight units, layout of
        pad_weights(phys, W_int); default: pad_weights itself, i.e. the integer
        weights). Pre-distortion passes continuous values within
        phys.programmable_range. All outputs are in our weight units; CrossSim
        works in its own (+/-w_max = device range, see physics.to_crosssim)."""
        from simulator import AnalogCore

        self.phys = phys
        self.n_out, self.n_in = W_int.shape
        self.Wp = pad_weights(phys, W_int)
        if programmed is not None:
            if programmed.shape != self.Wp.shape:
                raise ValueError(f"programmed shape {programmed.shape} != {self.Wp.shape}")
            lo, hi = phys.programmable_range
            if programmed.min() < lo - 1e-9 or programmed.max() > hi + 1e-9:
                raise ValueError(f"programmed values outside the device range [{lo}, {hi}]")
            self.Wp = np.asarray(programmed, dtype=float)
        # CrossSim's own digital offset, in its units (= phys.offset_units without headroom)
        self._c_cs = phys.w_max + phys.g_min / ((phys.g_max - phys.g_min) / phys.levels) if phys.is_offset else 0.0
        self.out_rows = output_rows(phys, self.n_out)
        self.n_analog = self.out_rows.stop  # analog outputs kept (incl. unit column)
        state = np.random.get_state()
        np.random.seed(seed)  # CrossSim draws programming error from numpy's global RNG
        try:
            self.core = AnalogCore(to_crosssim(phys, self.Wp), crosssim_params(phys, *self.Wp.shape))
        finally:
            np.random.set_state(state)
        if self.core.Ncores != 1:
            raise RuntimeError("block must map to exactly one CrossSim core")
        sub = self.core.cores[0][0]
        if (sub.min, sub.max) != (-float(phys.w_max), float(phys.w_max)):
            raise RuntimeError(f"CrossSim weight range {(sub.min, sub.max)} != +/-{phys.w_max}")
        self.rail_alpha: np.ndarray | float = 1.0
        if phys.is_offset:
            inner = sub.core
            orig_run = inner.run_xbar_mvm

            def run_with_rail(vector=None, core_neg=None):
                if vector is None:
                    vector = inner.vector_mvm
                return orig_run(vector * self.rail_alpha, core_neg)

            inner.run_xbar_mvm = run_with_rail
        else:
            orig = sub.dac.mvm.convert

            def convert_with_rail(vec):
                return orig(vec) * self.rail_alpha

            sub.dac.mvm.convert = convert_with_rail

    def _matmat(self, x: np.ndarray, alpha) -> np.ndarray:
        X = np.zeros((x.shape[0], self.Wp.shape[1]))
        X[:, : x.shape[1]] = x
        self.rail_alpha = np.asarray(alpha, dtype=float)[None, ...] if np.ndim(alpha) else float(alpha)
        try:
            return self.core.matmat(X.T).T
        finally:
            self.rail_alpha = 1.0

    def read(self, x: np.ndarray, alpha: np.ndarray | float = 1.0) -> np.ndarray:
        """Digital output of the block's columns as CrossSim computes it
        (offset encodings: after the digital offset subtraction; offset_unit:
        unit column first), in weight units. x: (batch, n_in); alpha: scalar
        or (batch,)."""
        y = self._matmat(x, alpha)[:, : self.n_analog]
        if self.phys.map_scale == 1.0:
            return y
        sx = x.sum(axis=1, keepdims=True)
        return (y + self._c_cs * sx) / self.phys.map_scale - self.phys.offset_units * sx

    def read_analog(self, x: np.ndarray, alpha: np.ndarray | float = 1.0) -> np.ndarray:
        """Analog column outputs in weight units (adds back the exact digital offset)."""
        y = self.read(x, alpha)
        if self.phys.is_offset:
            y = y + self.phys.offset_units * x.sum(axis=1, keepdims=True)
        return y

    def effective_matrix(self) -> np.ndarray:
        """Analog M_eff (n_analog, n_in) from the unit-vector responses."""
        M = self.core.matmat(np.eye(self.Wp.shape[1]))[: self.n_analog, : self.n_in]
        if self.phys.is_offset:
            M = M + self._c_cs  # each probe has sum(x) = 1
        return M / self.phys.map_scale


def ideal_matrix(phys: ArrayPhysics, W_int: np.ndarray) -> np.ndarray:
    """M_eff of a perfect array (no programming error, no wire resistance)."""
    W = np.asarray(W_int, dtype=float)
    if not phys.is_offset:
        return W
    M = W + phys.offset_units
    if phys.encoding == "offset_unit":
        M = np.vstack([np.full((1, W.shape[1]), phys.offset_units), M])
    return M


def _cache_path(phys: ArrayPhysics, W_int: np.ndarray, seed: int, backend: str, prefix: str = "meff",
                extra: str = "", ext: str = "npy") -> str:
    h = hashlib.sha1()
    h.update(phys.key().encode())
    h.update(np.ascontiguousarray(W_int, dtype=np.float64).tobytes())
    h.update(f"{W_int.shape}|{seed}|{backend}|{CROSSSIM_COMMIT}|{SOLVER_TOL}|{SOLVER_MAX_ITERS}|{PARAMS_VERSION}".encode())
    h.update(extra.encode())
    return os.path.join(_CACHE, f"{prefix}_{h.hexdigest()[:16]}.{ext}")


@dataclass(frozen=True)
class PredistortInfo:
    """Outcome of `predistort` for one block (errors in weight units, over the
    block's cells: its outputs (incl. the unit column) x its input rows)."""

    iterations: int
    converged: bool  # every cell that is not clipped meets the tolerance
    n_cells: int
    n_clipped: int  # cells pinned at G_max / G_min that still miss their target
    mean_abs_err_before: float  # integer weights programmed as-is
    mean_abs_err: float
    max_err_free: float  # cells not clipped
    max_err_clipped: float


_PREDISTORT_TAG = f"predistort|{PREDISTORT_VERSION}|{PREDISTORT_TOL}|{PREDISTORT_MAX_ITERS}"


def predistort(phys: ArrayPhysics, W_int: np.ndarray, use_cache: bool = True) -> tuple[np.ndarray, PredistortInfo]:
    """Programmed values (pad_weights layout) whose effective matrix with wire
    resistance and ideal devices matches ideal_matrix(phys, W_int).

    Iteration (Liu et al. 2014 solve the same least-squares target by gradient
    search): M = M_eff(P); P <- clip(P + (T - M) / a, -w_max, w_max), with
    a = M / (P + c) the cell's attenuation for the offset encodings (one
    stored value per cell, so this is a per-cell Newton step) and a = 1 for
    differential pairs (the weight drives one device of the pair). Only the
    block's own cells are adjusted; unused cells stay at G_min. Independent of
    the chip seed (no programming error), so one solve serves every chip.
    """
    Wp = pad_weights(phys, W_int)
    T = ideal_matrix(phys, W_int)
    n_an, n_in = T.shape
    if not phys.parasitics:
        return Wp, PredistortInfo(0, True, T.size, 0, 0.0, 0.0, 0.0, 0.0)
    wire_only = replace(phys, programming_error=None)
    path = _cache_path(wire_only, W_int, 0, "crosssim", "pred", _PREDISTORT_TAG, "npz")
    if use_cache and os.path.exists(path):
        d = np.load(path)
        info = PredistortInfo(**{k: d[k].item() for k in PredistortInfo.__dataclass_fields__})
        return d["P"], info

    def meff(P):
        return CrossSimBlock(wire_only, W_int, 0, programmed=P).effective_matrix()

    (lo, hi), c = phys.programmable_range, phys.offset_units
    P = Wp.copy()
    M = meff(P)
    err = T - M
    before = float(np.abs(err).mean())
    converged, it = False, 0
    for it in range(1, PREDISTORT_MAX_ITERS + 1):
        sub = P[:n_an, :n_in]
        a = np.clip(M / (sub + c), 0.5, 1.0) if phys.is_offset else 1.0
        P[:n_an, :n_in] = np.clip(sub + err / a, lo, hi)
        M = meff(P)
        err = T - M
        sub = P[:n_an, :n_in]
        pinned = ((sub >= hi) & (err > 0)) | ((sub <= lo) & (err < 0))
        if not (~pinned).any() or np.abs(err[~pinned]).max() < PREDISTORT_TOL:
            converged = True
            break
    info = PredistortInfo(
        iterations=it,
        converged=converged,
        n_cells=int(T.size),
        n_clipped=int(pinned.sum()),
        mean_abs_err_before=before,
        mean_abs_err=float(np.abs(err).mean()),
        max_err_free=float(np.abs(err[~pinned]).max()) if (~pinned).any() else 0.0,
        max_err_clipped=float(np.abs(err[pinned]).max()) if pinned.any() else 0.0,
    )
    if use_cache:
        os.makedirs(_CACHE, exist_ok=True)
        np.savez(path, P=P, **{k: getattr(info, k) for k in PredistortInfo.__dataclass_fields__})
    return P, info


def effective_matrix(
    phys: ArrayPhysics,
    W_int: np.ndarray,
    seed: int,
    backend: str = "crosssim",
    use_cache: bool = True,
    predistort_ir: bool = False,
) -> np.ndarray:
    """Analog effective matrix of block W_int programmed with programming-error
    seed `seed` (differential: n_out x n_in; offset_digital: the same, incl. the
    offset; offset_unit: (1 + n_out) x n_in with the unit column first).
    predistort_ir: program the IR-drop pre-distorted values (`predistort`)
    instead of the integer weights; a no-op without wire resistance."""
    if backend == "ideal":
        return ideal_matrix(phys, W_int)
    if backend != "crosssim":
        raise ValueError(f"unknown backend {backend!r}")
    predistort_ir = predistort_ir and phys.parasitics
    path = _cache_path(phys, W_int, seed, backend, extra=_PREDISTORT_TAG if predistort_ir else "")
    if use_cache and os.path.exists(path):
        return np.load(path)
    P = predistort(phys, W_int, use_cache)[0] if predistort_ir else None
    M = CrossSimBlock(phys, W_int, seed, programmed=P).effective_matrix()
    if use_cache:
        os.makedirs(_CACHE, exist_ok=True)
        np.save(path, M)
    return M


def predicted_read(phys: ArrayPhysics, M_eff: np.ndarray, x: np.ndarray, alpha) -> np.ndarray:
    """What CrossSim's `read` should return under the effective-matrix model:
    alpha scales the analog part; the digital offset (if any) is exact."""
    y = (x @ M_eff.T) * np.asarray(alpha, dtype=float).reshape(-1, 1)
    if phys.is_offset:
        y = y - phys.offset_units * x.sum(axis=1, keepdims=True)
    return y


def validate_effective_matrix(
    phys: ArrayPhysics, W_int: np.ndarray, seed: int, x_norm: np.ndarray, alpha: np.ndarray,
    programmed: np.ndarray | None = None,
) -> dict:
    """Compare the effective-matrix prediction with direct CrossSim reads at the same alpha."""
    blk = CrossSimBlock(phys, W_int, seed, programmed=programmed)
    M = blk.effective_matrix()
    direct = blk.read(x_norm, alpha)
    pred = predicted_read(phys, M, x_norm, alpha)
    scale = np.abs(direct).max()
    return {
        "max_abs_err_rel_to_max": float(np.abs(pred - direct).max() / scale),
        "unity_alpha_reproduces": float(
            np.abs(blk.read(x_norm, 1.0) - predicted_read(phys, M, x_norm, np.ones(len(x_norm)))).max() / scale
        ),
    }
