"""Hardware accuracy evaluator for a quantized MLP under a placement/schedule.

Per slot: the nominal rail current of every active array is estimated from
its read's row inputs and target conductances (proposal Eq. 3 inputs); the
supply model (exact linear solve by default, first-order optional) gives each
array's local rail and alpha = v_local / v_nom. Each read's analog output is
alpha * M_eff[:, rows] @ x (CrossSim physics captured in M_eff, see
backends.py), where x is the read's input: code / code_max for multi-level
reads, one input bit for bit-serial reads. It is digitized by the block's
fixed ADC and decoded according to the encoding:

  differential    ADC(alpha * y)
  offset_digital  ADC(alpha * y) - c * sum(x)            (offset digital, exact)
  offset_unit     ADC(alpha * y_w) - ADC(alpha * y_unit)  (unit column, same rail)

Bit-serial partial results are shift-added (weight 2^b / code_max), partial
sums over input partitions and row groups are added, output partitions
concatenated, and the digital post-processing of the quantized model (scale,
bias, ReLU, 4-bit requantization) produces the next layer's input codes.

Errors recorded per read, all against the ideal signal W[:, rows] @ x for the
same (hardware) input:
  err_no_supply  alpha = 1: within-array effects + ADC only
  err_alone      the array reads alone (its own supply drop only)
  err_scheduled  alpha from the actual slot
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .adc import ADC
from .backends import effective_matrix, ideal_matrix
from .hardware import Hardware
from .physics import ArrayPhysics, row_load_conductance
from .qmlp import QuantMLP, accuracy
from .supply import rail
from .workload import Block, Placement, Read, Schedule, Workload, check


@dataclass
class BlockModel:
    block: Block
    W_int: np.ndarray  # (n_out, n_in)
    M_eff: np.ndarray  # analog matrix, weight units per unit x (see physics.py)
    g_row: np.ndarray  # (n_in,) siemens summed over all physical columns
    adc: ADC  # fixed reference, weight units


@dataclass
class Chip:
    qm: QuantMLP
    wl: Workload
    phys: ArrayPhysics
    blocks: list[BlockModel]
    backend: str
    chip_seed: int
    predistort_ir: bool = False


def block_seed(chip_seed: int, block_id: int) -> int:
    """Programming-error seed: tied to the block, not to the array it occupies."""
    return (1_000_003 * chip_seed + block_id) % (2**32)


def layer_codes_software(qm: QuantMLP, x_codes: np.ndarray) -> list[np.ndarray]:
    """Integer input codes entering each layer in the software reference."""
    out, codes = [], x_codes
    for l in range(qm.n_layers):
        out.append(codes)
        y = (codes @ qm.W_int[l].T.astype(np.int64)) / qm.code_max
        codes = qm.finish_layer(l, y)
    return out


def layer_inputs_software(qm: QuantMLP, x_codes: np.ndarray) -> list[np.ndarray]:
    """x_norm entering each layer in the software reference."""
    return [c / qm.code_max for c in layer_codes_software(qm, x_codes)]


def read_input(wl: Workload, rid: int, block_codes: np.ndarray, code_max: int) -> tuple[np.ndarray, float]:
    """(x, weight) of a read: x over its enabled rows; the shift-add weight
    that converts its result to code_max-normalized weight units."""
    r: Read = wl.reads[rid]
    r0, r1 = wl.row_range(rid)
    c = block_codes[:, r0:r1]
    if r.plane is None:
        return c / code_max, 1.0
    return ((c >> r.plane) & 1).astype(float), 2.0**r.plane / code_max


def decode(phys: ArrayPhysics, adc: ADC, y_analog: np.ndarray, x: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Digitize an analog read at rail scale `a` (N,) and remove the offset."""
    q = adc(a[:, None] * y_analog)
    if phys.encoding == "offset_digital":
        return q - phys.offset_units * x.sum(axis=1, keepdims=True)
    if phys.encoding == "offset_unit":
        return q[:, 1:] - q[:, :1]
    return q


def build_chip(
    qm: QuantMLP,
    wl: Workload,
    phys: ArrayPhysics,
    x_calib: np.ndarray,
    chip_seed: int = 0,
    backend: str = "crosssim",
    adc_bits: int = 8,
    adc_percentile: float = 99.9,
    predistort_ir: bool = False,
) -> Chip:
    """Program every block and fix each block's ADC range from ideal analog
    outputs of its reads (software-model inputs, calibration images).
    predistort_ir: program IR-drop pre-distorted conductances (backends.predistort)."""
    calib = layer_codes_software(qm, qm.quantize_input(x_calib))
    blocks = []
    for b in wl.blocks:
        (i0, i1), (o0, o1) = b.in_range, b.out_range
        W = qm.W_int[b.layer][o0:o1, i0:i1]
        M = effective_matrix(phys, W, block_seed(chip_seed, b.id), backend, predistort_ir=predistort_ir)
        g_row = row_load_conductance(phys, W)[: i1 - i0]
        A = ideal_matrix(phys, W)
        ys = []
        for rid in wl.reads_of_block(b.id):
            x, _ = read_input(wl, rid, calib[b.layer][:, i0:i1], qm.code_max)
            r0, r1 = wl.row_range(rid)
            ys.append(x @ A[:, r0:r1].T)
        fs = float(np.percentile(np.abs(np.concatenate(ys)), adc_percentile))
        adc = ADC(adc_bits, max(fs, 1e-9), signed=not phys.is_offset)
        blocks.append(BlockModel(b, W, M, g_row, adc))
    return Chip(qm, wl, phys, blocks, backend, chip_seed, predistort_ir)


@dataclass
class ReadRecord:
    read: int
    block: int
    array: int
    slot: int
    i_load: np.ndarray  # (N,) nominal rail current, amperes
    alpha: np.ndarray  # (N,) scheduled
    alpha_alone: np.ndarray  # (N,)
    warn: np.ndarray  # (N,) bool
    invalid: np.ndarray  # (N,) bool
    err_no_supply: float = 0.0
    err_alone: float = 0.0
    err_scheduled: float = 0.0


@dataclass
class EvalResult:
    logits: np.ndarray
    reads: dict[int, ReadRecord] = field(default_factory=dict)

    def accuracy(self, y: np.ndarray) -> float:
        return accuracy(self.logits, y)

    def drop_frac(self, rid: int) -> np.ndarray:
        return 1.0 - self.reads[rid].alpha

    def slot_summary(self, s: Schedule) -> list[dict]:
        out = []
        for t, slot in enumerate(s.slots):
            recs = [self.reads[r] for r in slot]
            d = np.stack([1 - r.alpha for r in recs])  # (k, N)
            out.append({
                "slot": t, "reads": list(slot), "arrays": [r.array for r in recs],
                "mean_drop_pct": 100 * float(d.mean()), "max_drop_pct": 100 * float(d.max()),
                # spread of alpha among co-scheduled reads (gain mismatch), mean over images
                "alpha_spread_pct": 100 * float((d.max(0) - d.min(0)).mean()),
                "warn_frac": float(np.mean([r.warn.mean() for r in recs])),
                "invalid_frac": float(np.mean([r.invalid.mean() for r in recs])),
                "mean_load_mA": 1e3 * float(np.mean([r.i_load.mean() for r in recs])),
            })
        return out


def _rel_err(y: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(y - ref) / max(np.linalg.norm(ref), 1e-30))


def evaluate(
    chip: Chip,
    hw: Hardware,
    p: Placement,
    s: Schedule,
    x_codes: np.ndarray,
    rail_mode: str = "exact",
    alpha_mode: str = "actual",
    record_errors: bool = True,
) -> EvalResult:
    """alpha_mode: 'actual' | 'none' (no supply drop) | 'alone' (own drop only)
    | 'layer_mean' (each image's alpha averaged over the layer's reads: a
    diagnostic that keeps the average drop but removes gain mismatch)."""
    qm, wl, phys = chip.qm, chip.wl, chip.phys
    check(hw, wl, p, s)
    N = x_codes.shape[0]
    v_nom = hw.v_nom
    flag_kw = dict(warn_frac=hw.warn_drop_frac, invalid_frac=hw.invalid_drop_frac)
    layer_codes: dict[int, np.ndarray] = {0: np.asarray(x_codes)}
    acc = {l: np.zeros((N, qm.dims[l + 1])) for l in range(qm.n_layers)}
    pending: dict[int, list] = {l: [] for l in range(qm.n_layers)}  # layer_mean only
    res = EvalResult(logits=np.empty(0))
    done = {l: 0 for l in range(qm.n_layers)}
    n_reads = {l: len(wl.reads_of_layer(l)) for l in range(qm.n_layers)}

    def accumulate(rid, y_an, x, w, a):
        bm = chip.blocks[wl.reads[rid].block]
        y = decode(phys, bm.adc, y_an, x, a)
        o0, o1 = bm.block.out_range
        acc[bm.block.layer][:, o0:o1] += w * y
        if record_errors:
            rec = res.reads[rid]
            r0, r1 = wl.row_range(rid)
            ideal = x @ bm.W_int[:, r0:r1].T
            rec.err_no_supply = _rel_err(decode(phys, bm.adc, y_an, x, np.ones(N)), ideal)
            rec.err_alone = _rel_err(decode(phys, bm.adc, y_an, x, rec.alpha_alone), ideal)
            rec.err_scheduled = _rel_err(y, ideal)

    def finalize(layer: int):
        if alpha_mode == "layer_mean":
            a_mean = np.mean([res.reads[r].alpha for r in wl.reads_of_layer(layer)], axis=0)
            for rid, y_an, x, w in pending[layer]:
                accumulate(rid, y_an, x, w, a_mean)
            pending[layer] = []
        out = qm.finish_layer(layer, acc[layer])
        if layer == qm.n_layers - 1:
            res.logits = out
        else:
            layer_codes[layer + 1] = out

    for t, slot in enumerate(s.slots):
        arrs, loads, inputs = [], [], []
        for rid in slot:
            bm = chip.blocks[wl.reads[rid].block]
            layer = bm.block.layer
            if layer not in layer_codes:
                raise RuntimeError(f"read {rid}: layer {layer} input not ready")
            i0, i1 = bm.block.in_range
            x, w = read_input(wl, rid, layer_codes[layer][:, i0:i1], qm.code_max)
            r0, r1 = wl.row_range(rid)
            inputs.append((x, w, (r0, r1)))
            arrs.append(p[bm.block.id])
            loads.append(v_nom * (x @ bm.g_row[r0:r1]))
        I = np.stack(loads, axis=1)  # (N, k)
        R_sub = hw.R[np.ix_(arrs, arrs)]
        rr = rail(R_sub, I, v_nom, rail_mode, **flag_kw)
        for j, rid in enumerate(slot):
            alone = rail(R_sub[j:j + 1, j:j + 1], I[:, j:j + 1], v_nom, rail_mode, **flag_kw)
            rec = ReadRecord(
                read=rid, block=wl.reads[rid].block, array=arrs[j], slot=t,
                i_load=I[:, j], alpha=rr.alpha[:, j], alpha_alone=alone.alpha[:, 0],
                warn=rr.warn[:, j], invalid=rr.invalid[:, j],
            )
            res.reads[rid] = rec
            bm = chip.blocks[rec.block]
            x, w, (r0, r1) = inputs[j]
            y_an = x @ bm.M_eff[:, r0:r1].T
            if alpha_mode == "layer_mean":
                pending[bm.block.layer].append((rid, y_an, x, w))
            else:
                a = {"actual": rec.alpha, "none": np.ones(N), "alone": rec.alpha_alone}[alpha_mode]
                accumulate(rid, y_an, x, w, a)
        for rid in slot:
            layer = wl.blocks[wl.reads[rid].block].layer
            done[layer] += 1
            if done[layer] == n_reads[layer]:
                finalize(layer)
    return res
