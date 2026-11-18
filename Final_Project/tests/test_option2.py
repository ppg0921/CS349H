"""Option 2: bit-serial inputs, row groups, offset encodings, IR-drop pre-distortion."""

from dataclasses import replace

import numpy as np
import pytest

from reram_sim.adc import ADC
from reram_sim.backends import CrossSimBlock, ideal_matrix, predicted_read, predistort, validate_effective_matrix
from reram_sim.evaluator import build_chip, decode, evaluate
from reram_sim.hardware import branched_chain
from reram_sim.physics import ArrayPhysics, pad_weights, row_load_conductance
from reram_sim.qmlp import QuantMLP
from reram_sim.timing import TimingModel
from reram_sim.workload import (
    check,
    earliest_legal_schedule,
    partition_mlp,
    sequential_schedule,
    staggered_priority,
)

ENCODINGS = ["differential", "offset_digital", "offset_unit"]


def phys_small(enc, ideal=True, n=16):
    if ideal:
        return ArrayPhysics(rows=n, cols=n, programming_error=None, rp_row=0, rp_col=0, encoding=enc)
    return ArrayPhysics(rows=n, cols=n, encoding=enc)


def workload_for(phys, dims, rows_per_read=None, bit_serial=True):
    return partition_mlp(dims, phys.rows, phys.cols, phys.cols_per_output, phys.extra_cols,
                         phys.input_bits if bit_serial else None, rows_per_read)


# ---------------------------------------------------------------- workload


def test_partition_counts_for_the_classifier():
    off = workload_for(ArrayPhysics(encoding="offset_digital"), [784, 128, 10])
    assert [b.layer for b in off.blocks] == [0] * 7 + [1]  # full arrays: 128 outputs each
    assert len(off.reads_of_layer(0)) == 28 and len(off.reads_of_layer(1)) == 4
    l1 = off.reads_of_layer(1)
    assert all(set(off.reads[r].deps) == set(off.reads_of_layer(0)) for r in l1)
    unit = workload_for(ArrayPhysics(encoding="offset_unit"), [784, 128, 10])
    assert unit.blocks[0].phys_cols == 129
    diff = workload_for(ArrayPhysics(), [784, 128, 10])
    assert len(diff.blocks) == 15 and len(diff.reads) == 60
    grouped = workload_for(ArrayPhysics(encoding="offset_digital"), [784, 128, 10], rows_per_read=32)
    assert len(grouped.reads_of_block(0)) == 16  # 4 planes x 4 row groups
    assert len(grouped.reads_of_block(6)) == 4  # 16-row block: 1 group
    assert [grouped.row_range(r) for r in grouped.reads_of_block(0)[:4]] == [(0, 32), (32, 64), (64, 96), (96, 128)]
    assert [grouped.reads[r].plane for r in grouped.reads_of_block(0)[::4]] == [0, 1, 2, 3]


def test_bit_serial_schedules_are_legal_and_serialize_an_array():
    phys = phys_small("offset_digital")
    wl = workload_for(phys, [64, 16, 5])  # 4 layer-0 blocks x 4 planes, 1 layer-1 block
    hw = branched_chain(2, 4, 0.1, 0.1, 0.025, 16, 16, 0.2)
    p = {b.id: b.id for b in wl.blocks}
    aligned = earliest_legal_schedule(hw, wl, p)
    stag = earliest_legal_schedule(hw, wl, p, priority=staggered_priority(wl))
    for s in [sequential_schedule(wl), aligned, stag, earliest_legal_schedule(hw, wl, p, 3)]:
        check(hw, wl, p, s)
    assert aligned.n_slots == stag.n_slots == 8  # 4 planes per layer
    planes = lambda s, t: sorted(wl.reads[r].plane for r in s.slots[t])
    assert planes(aligned, 0) == [0, 0, 0, 0]  # every block applies its LSB together
    assert planes(stag, 0) == [0, 1, 2, 3]  # one of each bit
    with pytest.raises(Exception):
        earliest_legal_schedule(hw, wl, p, priority=list(reversed(range(len(wl.reads)))))


def test_timing_counts_every_plane_as_a_partial():
    phys = ArrayPhysics(rows=16, cols=16, programming_error=None, rp_row=0, rp_col=0)
    wl = workload_for(phys, [40, 12, 5])  # 6 layer-0 blocks (2 out parts) x 4 planes; 1 layer-1 block
    hw = branched_chain(2, 4, 0, 0, 0, 16, 16, 0.2)
    s = earliest_legal_schedule(hw, wl, {b.id: b.id for b in wl.blocks})
    tm = TimingModel(t_read=100, t_acc=5, t_post=10)
    # layer 0: 4 slots; each partition takes 3 partials per slot -> last at 415, ready 425;
    # layer 1: 4 slots from 425 -> ends 825, +5 +10 = 840
    assert tm.latency(wl, s) == pytest.approx(840)


# ---------------------------------------------------------------- physics


@pytest.mark.parametrize("enc", ["offset_digital", "offset_unit"])
def test_offset_row_load(enc):
    phys = ArrayPhysics(rows=4, cols=4, encoding=enc)
    W = np.array([[7.0, 0.0], [-7.0, 0.0]])  # 2 outputs x 2 inputs, 2 unused outputs
    g = row_load_conductance(phys, W)
    mid = (phys.g_min + phys.g_max) / 2  # stored zero weight
    unit = mid if enc == "offset_unit" else 0.0
    assert phys.offset_units == pytest.approx(7 + 1 / (38 / 14))
    assert g[0] == pytest.approx(phys.g_max + phys.g_min + 2 * phys.g_min + unit)
    assert g[1] == pytest.approx(2 * mid + 2 * phys.g_min + unit)


def test_digital_offset_error_is_amplified_unit_column_is_a_gain():
    rng = np.random.default_rng(0)
    W = rng.integers(-7, 8, size=(6, 10)).astype(float)
    x = rng.integers(0, 2, size=(50, 10)).astype(float)
    a = np.full(50, 0.97)
    adc = ADC(30, 1e3, signed=False)
    for enc in ["offset_digital", "offset_unit"]:
        phys = ArrayPhysics(encoding=enc)
        y = decode(phys, adc, x @ ideal_matrix(phys, W).T, x, a)
        sig = x @ W.T
        expect = a[:, None] * sig
        if enc == "offset_digital":
            expect = expect + (a - 1)[:, None] * phys.offset_units * x.sum(1, keepdims=True)
        assert np.allclose(y, expect, atol=1e-6)


# ---------------------------------------------------------------- CrossSim


@pytest.mark.parametrize("enc", ["offset_digital", "offset_unit"])
def test_crosssim_offset_analog_matrix_and_rail_hook(enc):
    rng = np.random.default_rng(1)
    W = rng.integers(-7, 8, size=(12, 20)).astype(float)
    X = rng.integers(0, 2, size=(30, 20)).astype(float)
    ideal = ArrayPhysics(rows=32, cols=32, programming_error=None, rp_row=0, rp_col=0, encoding=enc)
    blk = CrossSimBlock(ideal, W, seed=0)
    M = blk.effective_matrix()
    assert np.allclose(M, ideal_matrix(ideal, W), atol=1e-12)  # analog = W + c (+ unit column)
    # the rail scales the analog part only; the digital offset uses the unscaled input
    alpha = np.linspace(0.85, 1.0, 30)
    assert np.allclose(blk.read(X, alpha), predicted_read(ideal, M, X, alpha), atol=1e-10)


@pytest.mark.parametrize("enc", ENCODINGS)
def test_crosssim_effective_matrix_with_full_physics(enc):
    rng = np.random.default_rng(2)
    W = rng.integers(-7, 8, size=(12, 20)).astype(float)
    X = rng.integers(0, 2, size=(40, 20)).astype(float)
    res = validate_effective_matrix(phys_small(enc, ideal=False, n=32), W, seed=3, x_norm=X,
                                    alpha=np.linspace(0.8, 1, 40))
    assert res["max_abs_err_rel_to_max"] < 1e-8 and res["unity_alpha_reproduces"] < 1e-8


# ---------------------------------------------------------------- evaluator


def _model(rng, dims=(40, 12, 5), zero_bias=False):
    W = [rng.integers(-7, 8, size=(b, a)).astype(float) for a, b in zip(dims[:-1], dims[1:])]
    bias = [np.zeros(b) if zero_bias else rng.normal(0, 0.3, b) for b in dims[1:]]
    return QuantMLP(W_int=W, w_scale=[0.05] * len(W), bias=bias, act_clip=[3.0] * (len(W) - 1))


@pytest.mark.parametrize("enc", ENCODINGS)
@pytest.mark.parametrize("rows_per_read", [None, 8])
def test_ideal_bit_serial_hardware_matches_software(enc, rows_per_read):
    rng = np.random.default_rng(3)
    qm = _model(rng)
    phys = phys_small(enc)
    wl = workload_for(phys, qm.dims, rows_per_read)
    hw = branched_chain(2, 8, 0.5, 0.5, 0.1, 16, phys.physical_cols, 0.2)
    x = rng.integers(0, 16, size=(300, 40))
    p = {b.id: b.id for b in wl.blocks}
    chip = build_chip(qm, wl, phys, x_calib=x / 15.0, backend="ideal", adc_bits=30, adc_percentile=100)
    res = evaluate(chip, hw, p, earliest_legal_schedule(hw, wl, p), x, alpha_mode="none")
    assert np.allclose(res.logits, qm.forward_codes(x), atol=1e-5)
    assert all(r.err_no_supply < 1e-5 for r in res.reads.values())


def test_a_uniform_drop_is_a_gain_except_under_digital_offset():
    """Single linear layer, zero bias, the same alpha on every read of an image
    (layer_mean): differential and unit-column logits are exactly alpha times
    the reference. The digital offset adds (alpha - 1) c sum(x), which is the
    same for every output of a read: a common-mode shift. At the output layer
    argmax ignores it; before a ReLU / requantization it changes activations."""
    rng = np.random.default_rng(4)
    qm = QuantMLP(W_int=[rng.integers(-7, 8, size=(5, 40)).astype(float)], w_scale=[0.05],
                  bias=[np.zeros(5)], act_clip=[])
    x = rng.integers(0, 16, size=(500, 40))
    for enc in ENCODINGS:
        phys = phys_small(enc)
        wl = workload_for(phys, qm.dims)
        hw = branched_chain(1, 8, 2.0, 2.0, 2.0, 16, phys.physical_cols, 0.2)
        p = {0: 0, 1: 3, 2: 7}
        chip = build_chip(qm, wl, phys, x_calib=x / 15.0, backend="ideal", adc_bits=30, adc_percentile=100)
        s = earliest_legal_schedule(hw, wl, p)
        ref = evaluate(chip, hw, p, s, x, alpha_mode="none", record_errors=False).logits
        uni = evaluate(chip, hw, p, s, x, alpha_mode="layer_mean", record_errors=False)
        a = np.mean([r.alpha for r in uni.reads.values()], axis=0)[:, None]
        assert (1 - a).mean() > 0.005
        resid = uni.logits - a * ref
        if enc == "offset_digital":
            assert np.abs(resid).max() > 0.1  # not a gain ...
            assert np.allclose(resid, resid[:, :1], atol=1e-6)  # ... but common-mode per image
            assert np.array_equal(uni.logits.argmax(1), ref.argmax(1))
        else:
            assert np.abs(resid).max() < 1e-6


# ---------------------------------------------------------------- IR-drop pre-distortion


@pytest.mark.parametrize("enc", ENCODINGS)
def test_crosssim_stores_continuous_programmed_values(enc):
    """No hidden level quantization: an ideal array reproduces arbitrary values."""
    rng = np.random.default_rng(6)
    ideal = ArrayPhysics(rows=16, cols=16, programming_error=None, rp_row=0, rp_col=0, encoding=enc)
    W = rng.integers(-7, 8, size=(5, 12)).astype(float)
    P = pad_weights(ideal, W)
    rows = slice(1, 6) if enc == "offset_unit" else slice(0, 5)
    P[rows, :12] = rng.uniform(-7, 7, size=(5, 12))
    M = CrossSimBlock(ideal, W, seed=0, programmed=P).effective_matrix()
    expect = P[: M.shape[0], :12] + ideal.offset_units
    assert np.allclose(M, expect if ideal.is_offset else P[:5, :12], atol=1e-12)


@pytest.mark.parametrize("enc", ENCODINGS)
def test_predistortion_cancels_wire_drop_when_nothing_clips(enc):
    rng = np.random.default_rng(7)
    phys = ArrayPhysics(rows=32, cols=32, programming_error=None, rp_row=5.0, rp_col=5.0, encoding=enc)
    n_out = phys.outputs_per_array - 4
    # values that need no conductance above G_max after the boost
    W = (-rng.integers(0, 8, size=(n_out, 28)) if phys.is_offset else rng.integers(-5, 6, size=(n_out, 28))).astype(float)
    P, info = predistort(phys, W, use_cache=False)
    assert info.converged and info.n_clipped == 0 and info.mean_abs_err_before > 0.04
    M = CrossSimBlock(replace(phys, programming_error=None), W, 0, programmed=P).effective_matrix()
    assert np.abs(M - ideal_matrix(phys, W)).max() < 1e-3
    unused = np.ones(P.shape, bool)
    unused[: M.shape[0], :28] = False
    assert np.array_equal(P[unused], pad_weights(phys, W)[unused])  # only the block's cells move


def test_predistortion_clips_cells_that_need_more_than_g_max():
    rng = np.random.default_rng(8)
    phys = ArrayPhysics(rows=32, cols=32, programming_error=None, rp_row=10.0, rp_col=10.0, encoding="offset_digital")
    W = rng.integers(-7, 8, size=(28, 28)).astype(float)
    P, info = predistort(phys, W, use_cache=False)
    assert info.converged and info.n_clipped > 0
    assert info.max_err_free < 1e-3 < info.max_err_clipped
    assert info.mean_abs_err < info.mean_abs_err_before / 3
    assert P.max() <= phys.w_max and P.min() >= -phys.w_max


@pytest.mark.parametrize("enc", ENCODINGS)
def test_effective_matrix_holds_for_predistorted_arrays_with_full_physics(enc):
    rng = np.random.default_rng(9)
    phys = phys_small(enc, ideal=False, n=32)
    W = rng.integers(-7, 8, size=(12, 20)).astype(float)
    P, _ = predistort(phys, W, use_cache=False)
    X = rng.integers(0, 2, size=(40, 20)).astype(float)
    res = validate_effective_matrix(phys, W, seed=3, x_norm=X, alpha=np.linspace(0.8, 1, 40), programmed=P)
    assert res["max_abs_err_rel_to_max"] < 1e-8 and res["unity_alpha_reproduces"] < 1e-8


@pytest.mark.parametrize("enc", ENCODINGS)
def test_headroom_mapping_is_exact_in_weight_units(enc):
    """g_top < G_max: integer weights still read back as W (+ the new offset c),
    reads follow the effective-matrix model, and values up to G_max can be stored."""
    rng = np.random.default_rng(10)
    ideal = ArrayPhysics(rows=16, cols=16, programming_error=None, rp_row=0, rp_col=0, encoding=enc, g_top=27e-6)
    assert ideal.map_scale == pytest.approx(26 / 38)
    assert ideal.dG == pytest.approx(26e-6 / (14 if ideal.is_offset else 7))
    assert ideal.offset_units == pytest.approx(7 + 1e-6 / ideal.dG if ideal.is_offset else 0.0)
    W = rng.integers(-7, 8, size=(5, 12)).astype(float)
    blk = CrossSimBlock(ideal, W, seed=0)
    M = blk.effective_matrix()
    assert np.allclose(M, ideal_matrix(ideal, W), atol=1e-12)
    X = rng.integers(0, 2, size=(20, 12)).astype(float)
    alpha = np.linspace(0.85, 1.0, 20)
    assert np.allclose(blk.read(X, alpha), predicted_read(ideal, M, X, alpha), atol=1e-10)
    lo, hi = ideal.programmable_range
    P = pad_weights(ideal, W)
    rows = slice(1, 6) if enc == "offset_unit" else slice(0, 5)
    P[rows, :12] = rng.uniform(lo, hi, size=(5, 12))
    M = CrossSimBlock(ideal, W, seed=0, programmed=P).effective_matrix()
    assert np.allclose(M, P[: M.shape[0], :12] + ideal.offset_units, atol=1e-12)
    with pytest.raises(ValueError):
        P[rows.start, 0] = hi + 0.1
        CrossSimBlock(ideal, W, seed=0, programmed=P)


def test_headroom_lets_predistortion_reach_cells_that_clipped():
    rng = np.random.default_rng(8)
    W = rng.integers(-7, 8, size=(28, 28)).astype(float)
    base = ArrayPhysics(rows=32, cols=32, programming_error=None, rp_row=10.0, rp_col=10.0, encoding="offset_digital")
    _, clipped = predistort(base, W, use_cache=False)
    _, roomy = predistort(replace(base, g_top=26e-6), W, use_cache=False)
    assert clipped.n_clipped > 0 and roomy.n_clipped < clipped.n_clipped / 10
    assert roomy.converged and roomy.max_err_free < 1e-3


@pytest.mark.parametrize("enc", ENCODINGS)
def test_effective_matrix_holds_with_headroom_and_full_physics(enc):
    rng = np.random.default_rng(11)
    phys = replace(phys_small(enc, ideal=False, n=32), g_top=27e-6)
    W = rng.integers(-7, 8, size=(12, 20)).astype(float)
    P, _ = predistort(phys, W, use_cache=False)
    X = rng.integers(0, 2, size=(40, 20)).astype(float)
    res = validate_effective_matrix(phys, W, seed=3, x_norm=X, alpha=np.linspace(0.8, 1, 40), programmed=P)
    assert res["max_abs_err_rel_to_max"] < 1e-8 and res["unity_alpha_reproduces"] < 1e-8


def test_cache_keys_without_headroom_are_unchanged():
    assert ArrayPhysics().key() == ArrayPhysics(g_top=None).key()
    assert ArrayPhysics().key() != ArrayPhysics(g_top=30e-6).key()
