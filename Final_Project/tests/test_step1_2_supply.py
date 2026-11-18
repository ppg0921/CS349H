import numpy as np
import pytest

from reram_sim.hardware import branched_chain
from reram_sim.supply import exact_linear, first_order
from reram_sim.toy import fixture_hardware
from reram_sim.workload import (
    Block, IllegalMapping, Read, Schedule, Workload, check, earliest_legal_schedule,
    move_block, partition_mlp, sequential_schedule,
)

PLAN_R = np.array([[5, 5, 1, 1], [5, 5, 1, 1], [1, 1, 5, 5], [1, 1, 5, 5]], float)


def test_fixture_coupling_matrix_matches_plan():
    assert np.allclose(fixture_hardware().R, PLAN_R)


def test_shared_path_rule_matches_nodal_analysis():
    hw = branched_chain(3, 4, r_trunk=0.7, r_branch=1.3, r_tap=0.4, rows=8, cols=8, v_nom=0.2)
    nodes = [a.node for a in hw.arrays]
    assert np.allclose(hw.R, hw.supply.transfer_resistance(nodes))


def test_chain_example_from_discussion():
    hw = branched_chain(2, 4, r_trunk=1, r_branch=1, r_tap=1, rows=8, cols=8, v_nom=0.2)
    expect_a = np.array([[2, 2, 2, 2], [2, 3, 3, 3], [2, 3, 4, 4], [2, 3, 4, 5]], float)
    assert np.allclose(hw.R[:4, :4], expect_a)
    assert np.allclose(hw.R[:4, 4:], 1.0)


@pytest.mark.parametrize(
    "active, drop_mv",
    [([0], 1.0), ([0, 1], 2.0), ([0, 2], 1.2)],
)
def test_fixture_first_order_drops(active, drop_mv):
    hw = fixture_hardware()
    i = np.zeros(4)
    i[active] = 200e-6
    rr = first_order(hw.R, i, hw.v_nom)
    assert np.allclose(rr.delta_v[active], drop_mv * 1e-3)


def test_zero_supply_resistance_gives_zero_drop():
    hw = fixture_hardware(r_trunk=0, r_branch=0)
    rr = first_order(hw.R, np.full(4, 200e-6), hw.v_nom)
    assert np.all(rr.delta_v == 0)


def test_exact_matches_first_order_to_second_order():
    hw = fixture_hardware()
    g = np.array([1e-3, 0, 1e-3, 0])  # 200 uA each at 0.2 V
    ex = exact_linear(hw.R, g, hw.v_nom)
    # closed forms: single branch node with 1k load on each branch
    assert ex.v_local[0] == pytest.approx(0.2 / 1.006, rel=1e-12)
    fo = first_order(hw.R, g * hw.v_nom, hw.v_nom)
    assert abs(fo.delta_v[0] - ex.delta_v[0]) / ex.delta_v[0] < 0.01


def test_out_of_range_flags():
    hw = fixture_hardware(r_trunk=100, r_branch=400)
    rr = first_order(hw.R, np.array([200e-6, 200e-6, 0, 0]), hw.v_nom)
    assert rr.invalid[0] and rr.invalid[1] and not rr.invalid[2]
    rr = first_order(fixture_hardware(r_trunk=10, r_branch=40).R, np.array([200e-6, 0, 0, 0]), 0.2)
    assert rr.warn[0] and not rr.invalid[0]


def test_legality_checks():
    hw = fixture_hardware()
    wl = Workload([Block(0, 0, (0, 2), (0, 2), 2, 2), Block(1, 1, (0, 2), (0, 2), 2, 2)],
                  [Read(0, 0), Read(1, 1, deps=(0,))])
    check(hw, wl, {0: 0, 1: 1}, Schedule([[0], [1]]))
    with pytest.raises(IllegalMapping):  # consumer in the same slot as producer
        check(hw, wl, {0: 0, 1: 1}, Schedule([[0, 1]]))
    with pytest.raises(IllegalMapping):  # two blocks on one array
        check(hw, wl, {0: 0, 1: 0})
    with pytest.raises(IllegalMapping):  # read missing
        check(hw, wl, {0: 0, 1: 1}, Schedule([[0]]))
    big = Workload([Block(0, 0, (0, 3), (0, 1), 3, 2)], [Read(0, 0)])
    with pytest.raises(IllegalMapping):  # does not fit 2x2 array
        check(hw, big, {0: 0})


def test_move_to_occupied_array_swaps():
    assert move_block({0: 0, 1: 1}, 0, 1) == {0: 1, 1: 0}
    assert move_block({0: 0, 1: 1}, 0, 3) == {0: 3, 1: 1}


def test_mlp_partition_and_schedules():
    wl = partition_mlp([784, 128, 10], array_rows=128, array_cols=128)
    l0 = [b for b in wl.blocks if b.layer == 0]
    l1 = [b for b in wl.blocks if b.layer == 1]
    assert len(l0) == 14 and len(l1) == 1
    assert l0[-1].in_range == (768, 784) and l0[-1].phys_rows == 16
    assert set(wl.reads[l1[0].id].deps) == {b.id for b in l0}
    hw = branched_chain(2, 16, 0.1, 0.1, 0.1, 128, 128, 0.2)
    p = {b.id: b.id for b in wl.blocks}
    seq = sequential_schedule(wl)
    check(hw, wl, p, seq)
    assert seq.n_slots == 15
    asap = earliest_legal_schedule(hw, wl, p)
    check(hw, wl, p, asap)
    assert asap.n_slots == 2
    capped = earliest_legal_schedule(hw, wl, p, max_concurrent=4)
    check(hw, wl, p, capped)
    assert capped.n_slots == 4 + 1
