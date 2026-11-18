import numpy as np
import pytest

from reram_sim.evaluator import build_chip, evaluate
from reram_sim.hardware import branched_chain
from reram_sim.physics import ArrayPhysics
from reram_sim.qmlp import QuantMLP
from reram_sim.timing import TimingModel
from reram_sim.workload import Schedule, earliest_legal_schedule, partition_mlp, sequential_schedule

PHYS = ArrayPhysics(rows=16, cols=16, programming_error=None, rp_row=0, rp_col=0)


def _model(rng, dims=(40, 12, 5), zero_bias=False):
    W = [rng.integers(-7, 8, size=(b, a)).astype(float) for a, b in zip(dims[:-1], dims[1:])]
    bias = [np.zeros(b) if zero_bias else rng.normal(0, 0.3, b) for b in dims[1:]]
    return QuantMLP(W_int=W, w_scale=[0.05, 0.05], bias=bias, act_clip=[3.0])


def _setup(rng, zero_bias=False, r=0.5):
    qm = _model(rng, zero_bias=zero_bias)
    wl = partition_mlp(qm.dims, PHYS.rows, PHYS.cols)  # 3x2 + 1x1 blocks
    hw = branched_chain(2, 4, r, r, r / 4, PHYS.rows, PHYS.cols, 0.2)
    x = rng.integers(0, 16, size=(300, 40))
    p = {b.id: b.id for b in wl.blocks}
    return qm, wl, hw, x, p


def test_ideal_hardware_matches_software():
    rng = np.random.default_rng(0)
    qm, wl, hw, x, p = _setup(rng)
    chip = build_chip(qm, wl, PHYS, x_calib=x / 15.0, backend="ideal", adc_bits=24, adc_percentile=100)
    res = evaluate(chip, hw, p, sequential_schedule(wl), x, alpha_mode="none")
    assert np.allclose(res.logits, qm.forward_codes(x), atol=1e-4)
    assert all(r.err_no_supply < 1e-5 for r in res.reads.values())


def test_zero_supply_resistance_equals_no_drop():
    rng = np.random.default_rng(1)
    qm, wl, hw, x, p = _setup(rng, r=0.0)
    chip = build_chip(qm, wl, PHYS, x_calib=x / 15.0, backend="ideal")
    s = earliest_legal_schedule(hw, wl, p)
    a = evaluate(chip, hw, p, s, x)
    b = evaluate(chip, hw, p, s, x, alpha_mode="none")
    assert np.array_equal(a.logits, b.logits)


def test_uniform_gain_is_harmless_without_bias():
    """Problem 1: on a single linear layer with zero bias, a common alpha on
    every partial sum only rescales the logits, so argmax is unchanged; alpha
    that differs between summed input partitions can change predictions."""
    rng = np.random.default_rng(2)
    qm = QuantMLP(W_int=[rng.integers(-7, 8, size=(5, 40)).astype(float)], w_scale=[0.05],
                  bias=[np.zeros(5)], act_clip=[])
    wl = partition_mlp(qm.dims, PHYS.rows, PHYS.cols)  # 3 input partitions, 1 output block
    hw = branched_chain(1, 8, 5.0, 5.0, 5.0, PHYS.rows, PHYS.cols, 0.2)
    p = {0: 0, 1: 3, 2: 7}  # different taps -> different alpha in one slot
    x = rng.integers(0, 16, size=(500, 40))
    chip = build_chip(qm, wl, PHYS, x_calib=x / 15.0, backend="ideal", adc_bits=24, adc_percentile=100)
    s = earliest_legal_schedule(hw, wl, p)
    ref = evaluate(chip, hw, p, s, x, alpha_mode="none", record_errors=False).logits.argmax(1)
    uni = evaluate(chip, hw, p, s, x, alpha_mode="layer_mean", record_errors=False)
    act = evaluate(chip, hw, p, s, x, alpha_mode="actual", record_errors=False)
    assert (1 - uni.reads[0].alpha).mean() > 0.01  # a real drop
    assert np.array_equal(uni.logits.argmax(1), ref)
    assert not np.allclose(act.reads[0].alpha, act.reads[2].alpha)


def test_supply_drop_reduces_signal_and_records_slots():
    rng = np.random.default_rng(3)
    qm, wl, hw, x, p = _setup(rng, r=2.0)
    chip = build_chip(qm, wl, PHYS, x_calib=x / 15.0, backend="ideal")
    s = earliest_legal_schedule(hw, wl, p)
    res = evaluate(chip, hw, p, s, x)
    summ = res.slot_summary(s)
    assert len(summ) == s.n_slots and summ[0]["mean_drop_pct"] > 0
    for r in res.reads.values():
        assert np.all(r.alpha <= r.alpha_alone + 1e-15)  # sharing never helps
        assert r.err_scheduled >= r.err_alone - 1e-12


def test_timing_model():
    wl = partition_mlp([40, 12, 5], 16, 16)  # layer 0: 3 in-parts x 2 out-parts; layer 1: 1
    tm = TimingModel(t_read=100, t_acc=5, t_post=10)
    seq = sequential_schedule(wl)
    # 6 layer-0 reads back to back; partition ready after its 3rd partial
    # (read ids 0,2,4 -> out part 0; 1,3,5 -> out part 1). Last ends at 600,
    # +5 acc +10 post = 615; layer-1 read 615..715, +5 +10 = 730.
    assert tm.latency(wl, seq) == pytest.approx(730)
    hw = branched_chain(2, 4, 0, 0, 0, 16, 16, 0.2)
    asap = earliest_legal_schedule(hw, wl, {b.id: b.id for b in wl.blocks})
    # all six in slot 0 (ends 100); each partition adds 3 partials: 115, +10 -> 125;
    # layer-1 read 125..225 -> 240
    assert tm.latency(wl, asap) == pytest.approx(240)
    with pytest.raises(ValueError):
        tm.latency(wl, Schedule([[6], [0, 1, 2, 3, 4, 5]]))
