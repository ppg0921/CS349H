"""Mapper: rail score, placement climb, serialization, cleanup, row candidates."""

import numpy as np
import pytest

from reram_sim import mapper as M
from reram_sim.evaluator import build_chip, evaluate, read_input
from reram_sim.physics import ArrayPhysics
from reram_sim.qmlp import QuantMLP
from reram_sim.topology import parse_topology
from reram_sim.workload import check, sequential_schedule

TOPO = parse_topology({"array": {"rows": 16, "cols": 16}, "supplies": [
    {"name": "T", "r": 1.0, "children": [
        {"name": "A", "r": 1.0, "chain": {"n": 4, "r_tap": 0.25}},  # arrays 0-3
        {"name": "B", "r": 1.0, "chain": {"n": 4, "r_tap": 0.25}},  # arrays 4-7
    ]}]})
PHYS = ArrayPhysics(rows=16, cols=16, programming_error=None, rp_row=0, rp_col=0, encoding="offset_digital")


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(7)
    dims = (64, 16, 5)  # 4 layer-0 blocks + 1 layer-1 block on 16x16 arrays
    W = [rng.integers(-7, 8, size=(b, a)).astype(float) for a, b in zip(dims[:-1], dims[1:])]
    qm = QuantMLP(W_int=W, w_scale=[0.05] * 2, bias=[rng.normal(0, 0.3, b) for b in dims[1:]], act_clip=[3.0])
    x = rng.integers(0, 16, size=(400, 64))
    return qm, x, qm.forward_codes(x).argmax(1)


@pytest.fixture(scope="module")
def cache():
    return {}


def n_moves(lines):
    return sum(line.strip().startswith("move ") for line in lines)


def problem(model, cache, scale, budget, cls=M.Problem):
    qm, x, y = model
    return cls(qm, PHYS, TOPO.hardware(PHYS, scale), x / 15.0, {"search": (x, y)}, budget,
               backend="ideal", cache=cache)


def test_rail_score_is_the_mean_weighted_first_order_drop(model):
    qm, x, _ = model
    prob = problem(model, {}, 0.2, 1.0)
    wl, hw = prob.workload(prob.unsplit), prob.hw
    chip = build_chip(qm, wl, PHYS, x / 15.0, backend="ideal", adc_bits=30, adc_percentile=100)
    p = {0: 3, 1: 4, 2: 0, 3: 6, 4: 1}
    s = M.max_overlap(hw, wl, p, staggered=True)
    score = M.RailScore(chip, hw, x)
    # exact ADC: hardware layer inputs equal the software ones the score uses
    res = evaluate(chip, hw, p, s, x, rail_mode="first_order", alpha_mode="none")
    c = {r.id: 2.0 ** r.plane / qm.code_max for r in wl.reads}
    brute = 0.0
    for slot in s.slots:
        I = np.stack([res.reads[r].i_load for r in slot], axis=1)
        a = [p[wl.reads[r].block] for r in slot]
        drop = I @ hw.R[np.ix_(a, a)].T / hw.v_nom
        brute += float(np.mean(np.sum(np.array([c[r] for r in slot]) * I * drop, axis=1)))
    assert score.total(s, p) == pytest.approx(brute, rel=1e-9)
    Q = score.block_matrix(s)
    for perm in [np.arange(5), np.array([7, 2, 5, 0, 3]), np.array([1, 6, 4, 3, 0])]:
        q = {b: int(perm[b]) for b in range(5)}
        assert score.total(s, q) == pytest.approx(float(np.sum(hw.R[np.ix_(perm, perm)] * Q)), rel=1e-12)
    r0 = s.slots[3][0]  # cross() is the change of the slot score when one read leaves it
    others = [r for r in s.slots[3] if r != r0]
    arr = score.arrays(p)
    assert score.slot(s.slots[3], arr) - score.slot(others, arr) - score.slot([r0], arr) == pytest.approx(
        score.cross(r0, others, arr), rel=1e-12)


def test_placement_climb_spreads_layer0_over_branches(model, cache):
    prob = problem(model, cache, 0.2, 1.0)
    wl = prob.workload(prob.unsplit)
    score = M.RailScore(prob.chip(prob.unsplit), prob.hw, model[1])
    p0 = M.packed(wl)  # all four layer-0 blocks on branch A
    s = M.max_overlap(prob.hw, wl, p0, staggered=True)
    ranked = M.climb_placement(score, s, p0, prob.usable_arrays(), top_k=5)
    assert ranked[0][0] < score.total(s, p0)
    assert [v for v, _ in ranked] == sorted(v for v, _ in ranked)
    best = ranked[0][1]
    assert sorted(best.values()) == sorted(set(best.values())) and max(best.values()) < 8
    branch = [best[b] // 4 for b in range(4)]
    assert sorted(branch) == [0, 0, 1, 1]
    check(prob.hw, wl, best, s)


def test_zero_resistance_keeps_max_overlap(model, cache):
    prob = problem(model, cache, 0.0, 0.5)
    r = M.full(prob)
    wl = prob.workload(prob.unsplit)
    base = prob.latency_ns(prob.unsplit, M.max_overlap(prob.hw, wl, M.packed(wl), False))
    assert r.feasible and r.rows == prob.unsplit and r.supply_loss_pp == 0.0
    assert r.latency_ns == pytest.approx(base)
    assert n_moves(r.log) == 0


def test_full_meets_the_budget_and_is_not_slower_than_the_baselines(model, cache):
    res = {m: M.METHODS[m](problem(model, cache, 0.2, 2.0)) for m in M.METHODS}
    assert all(r.feasible for r in res.values())
    for r in res.values():
        prob = problem(model, cache, 0.2, 2.0)
        check(prob.hw, prob.workload(r.rows), r.placement, r.schedule)
        assert prob.supply_loss(r.rows, r.placement, r.schedule) == pytest.approx(r.supply_loss_pp)
        assert r.supply_loss_pp <= 2.0
    assert res["full"].latency_ns <= res["serialize_only"].latency_ns <= res["cap_sweep"].latency_ns
    assert n_moves(res["full"].log) > 0  # this case needs serialization


def test_unreachable_budget_is_reported_infeasible(model, cache):
    for m, fn in M.METHODS.items():
        r = fn(problem(model, cache, 0.2, -1.0))
        assert not r.feasible, m
    r = M.full(problem(model, cache, 0.2, -1.0))
    assert any("skip serialization" in line for line in r.log)


def test_serialization_ends_fully_sequential_when_nothing_suffices(model, cache):
    prob = problem(model, cache, 0.2, -1.0)
    rows = prob.unsplit
    wl = prob.workload(rows)
    p = M.packed(wl)
    s0 = M.max_overlap(prob.hw, wl, p, staggered=True)
    score = M.RailScore(prob.chip(rows), prob.hw, model[1])
    log = M.Trace()
    s, loss, ok = M.serialize(prob, rows, p, s0, score, log)
    assert not ok and all(len(t) == 1 for t in s.slots) and s.n_slots == len(wl.reads)
    assert score.total(s, p) < score.total(s0, p)
    check(prob.hw, wl, p, s)


class _Scripted(M.Problem):
    """Over budget for the first three simulations, within it afterwards."""

    def supply_loss(self, rows, p, s, split="search", seed=None):
        self.calls = getattr(self, "calls", 0) + 1
        return 5.0 if self.calls <= 3 else 0.0


def test_cleanup_removes_slots_that_are_not_needed(model, cache):
    prob = problem(model, cache, 0.2, 1.0, cls=_Scripted)
    rows = prob.unsplit
    wl = prob.workload(rows)
    p = M.packed(wl)
    s0 = M.max_overlap(prob.hw, wl, p, staggered=True)
    score = M.RailScore(prob.chip(rows), prob.hw, model[1])
    log = M.Trace()
    s, loss, ok = M.serialize(prob, rows, p, s0, score, log)
    assert ok and loss == 0.0
    assert n_moves(log.lines) == 3
    assert any("cleanup" in line for line in log.lines)
    assert s.n_slots == s0.n_slots  # every added slot was dissolved
    check(prob.hw, wl, p, s)


class _PerChip(M.Problem):
    """Chip 1 loses 3 pp more than chip 0; chips 0 and 2 see the real (ideal-array) loss."""

    def chip_loss(self, rows, p, s, split, seed):
        return super().chip_loss(rows, p, s, split, seed) + (3.0 if seed == 1 else 0.0)


def test_budget_holds_on_the_worst_search_chip(model, cache):
    qm, x, y = model
    hw = TOPO.hardware(PHYS, 0.0)  # no drop: every real loss is 0
    one = _PerChip(qm, PHYS, hw, x / 15.0, {"search": (x, y)}, 1.0, backend="ideal", cache=cache)
    three = _PerChip(qm, PHYS, hw, x / 15.0, {"search": (x, y)}, 1.0, search_seeds=(0, 1, 2),
                     backend="ideal", cache=cache)
    wl = one.workload(one.unsplit)
    p, s = M.packed(wl), sequential_schedule(wl)
    assert three.chip_losses(one.unsplit, p, s) == (0.0, 3.0, 0.0)
    assert three.supply_loss(one.unsplit, p, s) == 3.0 and three.supply_loss(one.unsplit, p, s, seed=2) == 0.0
    assert M.full(one).feasible  # chip 0 alone meets the budget at max overlap
    r = M.full(three)
    assert not r.feasible  # chip 1 misses it with every mapping
    assert three.n_sim == len(three._counted) > 0  # one count per mapping, not per chip


def test_row_candidates_are_ordered_and_respect_the_array_count(model, cache):
    prob = problem(model, cache, 0.2, 1.0)
    cands = M.row_candidates(prob)
    fit = [c for c in cands if c["base_latency_ns"] is not None]
    assert [c["rows"] for c in fit] == [(16, 16), (16, 8), (16, 4)]
    assert [c["base_latency_ns"] for c in fit] == sorted(c["base_latency_ns"] for c in fit)
    skipped = {c["rows"]: c["status"] for c in cands if c["base_latency_ns"] is None}
    assert set(skipped) == {(8, 8), (8, 4), (4, 4)} and "needs 10 arrays" in skipped[(8, 8)]


def test_without_array_split_rows_per_array_stays_at_the_array_rows(model, cache):
    qm, x, y = model
    prob = M.Problem(qm, PHYS, TOPO.hardware(PHYS, 0.2), x / 15.0, {"search": (x, y)}, 1.0,
                     array_split=False, backend="ideal", cache=cache)
    fit = [c["rows"] for c in M.row_candidates(prob) if c["base_latency_ns"] is not None]
    assert fit == [(16, 16), (16, 8), (16, 4)]
    assert all(c["rows"][0] == 16 for c in M.row_candidates(prob))
    assert M.full(prob).rows[0] == 16


def test_simulated_placements_are_at_least_one_percent_apart(model, cache):
    prob = problem(model, cache, 0.2, 1.0)
    wl = prob.workload(prob.unsplit)
    score = M.RailScore(prob.chip(prob.unsplit), prob.hw, model[1])
    p0 = M.packed(wl)
    s = M.max_overlap(prob.hw, wl, p0, staggered=True)
    v = [x for x, _ in M.climb_placement(score, s, p0, prob.usable_arrays(), top_k=8)]
    assert len(v) > 1 and all(b > 1.01 * a for a, b in zip(v, v[1:]))
    assert len(M.climb_placement(score, s, p0, prob.usable_arrays(), top_k=1)) == 1
    assert prob.top_k == 1  # the default: simulate only the climb's end point


def test_supply_loss_is_measured_against_the_unsplit_floor(model, cache):
    prob = problem(model, cache, 0.0, 1.0)
    for rows in [(16, 16), (16, 8)]:
        wl = prob.workload(rows)
        p, s = M.packed(wl), sequential_schedule(wl)
        floor_acc = evaluate(prob.chip(rows), prob.hw, p, s, model[1], alpha_mode="none",
                             record_errors=False).accuracy(model[2])
        assert prob.supply_loss(rows, p, s) == pytest.approx(prob.a_ref() - floor_acc)
    assert prob.supply_loss((16, 16), M.packed(prob.workload((16, 16))),
                            sequential_schedule(prob.workload((16, 16)))) == 0.0


def test_serialization_stops_once_it_cannot_beat_the_best(model, cache):
    prob = problem(model, cache, 0.2, -1.0)
    rows = prob.unsplit
    wl = prob.workload(rows)
    p = M.packed(wl)
    s0 = M.max_overlap(prob.hw, wl, p, staggered=True)
    score = M.RailScore(prob.chip(rows), prob.hw, model[1])
    log = M.Trace()
    bound = prob.latency_ns(rows, s0) + 1.0  # any added slot reaches it
    s, loss, ok = M.serialize(prob, rows, p, s0, score, log, latency_bound=bound)
    assert not ok and n_moves(log.lines) == 0 and "best feasible" in log.lines[-1]
    assert s.n_slots == s0.n_slots + 1
