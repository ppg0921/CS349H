"""Accuracy-constrained mapper: row split, placement and schedule (plan Steps 5-6
as agreed on 2026-11-15).

Objective. Minimize single-inference latency T subject to

    supply loss = max over search chips k of  A_ref,k - A_HW,k(p, s)  <= budget
                                              (percentage points, search set)

A_ref,k is the accuracy of the UNSPLIT partition (rows per array = rows per
read = array rows) on chip k with no supply drop. A row split that lowers the
no-drop accuracy is therefore charged to the budget. The search chips are
programming-error seeds (default: chip 0 only); the budget must hold on the
worst of them, so the mapping does not rely on one chip's errors (decided
2026-11-16).

Decisions (one row setting for the whole chip):
  rows_per_array  rows of each block. Fewer rows split a matmul across more
                  arrays: same slots, more arrays (needs free arrays). Only
                  with array_split=True: such a layout is a separate write
                  with its own programming error, which the unsplit
                  reference does not share, so its loss on a chip the search
                  never saw is not predictable from the search chips (main
                  comparison: array_split=False, decided 2026-11-16).
  rows_per_read   rows enabled by each read. Fewer rows: more reads of the
                  same array, more slots.
  placement       block -> physical array.
  schedule        which reads share a slot (incl. the bit-plane order).

Search (`full`). Row candidates (rows_per_array, rows_per_read) with
rows_per_read <= rows_per_array are visited in order of their max-overlap
latency (the fastest a candidate can be); the search stops when the next
candidate's max-overlap latency is no better than the best feasible result.
Per candidate:
  0. start: packed placement (block i on array i, arrays in topology order),
     max-overlap schedule (every read in the first slot its array and
     dependencies allow).
  1. placement: hill-climb on the rail score (move a block to a free array, or
     swap two blocks) and simulate the climb's end point (top_k = 1). With
     top_k > 1 the next-best placements are simulated too, skipping any whose
     rail score is within 1% of one already kept: those are near-copies (one
     block one tap along, two similar blocks swapped) that measure the same up
     to noise, so simulating them only picks the luckiest measurement
     (decided 2026-11-16; earlier runs used top_k = 8). Then keep the better
     of the aligned and the staggered bit-plane order (simulated).
  2. serialization, while over budget: take the read whose removal would cut
     the rail score most (among slots with >= 2 reads); move it to the existing
     slot where it adds the least score if that is still a net reduction,
     otherwise to a new slot at the end of its layer; simulate.
  3. cleanup: for each slot added in step 2 (newest first) try to put its reads
     back; keep the change if the budget still holds (one slot less).
Baselines on the unsplit partition and packed placement: `cap_sweep` (fastest
earliest-legal schedule with at most k reads per slot that meets the budget)
and `serialize_only` (steps 0, plane order, 2 and 3; no placement or row split).

Rail score (a cheap proxy, no accuracy simulation). For a slot, with each
read's nominal rail current I_j over the search images (software layer
inputs), first-order drop_j = sum_k R[p_j, p_k] I_k / v_nom, and its shift-add
weight c_j = 2^plane / code_max:

    score(slot) = sum_j c_j E[I_j drop_j] = sum_{j,k} c_j R[p_j, p_k] E[I_j I_k] / v_nom

Why this weighting: under digital offset a read's error is about drop_j times
its analog output (offset included), whose sum over columns is proportional to
I_j; the shift-add then scales it by c_j. A read that draws little current
adds little error even where the drop is large, and an MSB-plane read counts
8x an LSB-plane read. The score only ranks moves; feasibility is always
decided by the full simulator.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .evaluator import Chip, build_chip, evaluate, layer_codes_software, read_input
from .hardware import Hardware
from .physics import ArrayPhysics
from .qmlp import QuantMLP, accuracy
from .timing import TimingModel
from .workload import (
    Placement,
    Schedule,
    Workload,
    check,
    earliest_legal_schedule,
    partition_mlp,
    sequential_schedule,
    staggered_priority,
)

# ---------------------------------------------------------------- problem


class Problem:
    """One mapping problem: model, physics, hardware, data, budget. Chips and
    reference accuracies are built on demand and memoized in `cache`, which
    may be shared by problems that use the same physics (chips do not depend
    on the hardware)."""

    def __init__(
        self,
        qm: QuantMLP,
        phys: ArrayPhysics,
        hw: Hardware,
        x_calib: np.ndarray,
        data: dict[str, tuple[np.ndarray, np.ndarray]],  # split -> (input codes, labels)
        budget_pp: float,
        search_seeds: tuple[int, ...] = (0,),
        timing: TimingModel | None = None,
        rows_options: tuple[int, ...] | None = None,
        array_split: bool = True,  # False: rows_per_array is always the array's row count
        top_k: int = 1,
        backend: str = "crosssim",
        cache: dict | None = None,
    ):
        self.qm, self.phys, self.hw = qm, phys, hw
        self.x_calib, self.data = x_calib, data
        self.budget = budget_pp
        self.search_seeds = tuple(search_seeds)
        self.seed = self.search_seeds[0]  # chip for the rail score and single-chip defaults
        self.tm = timing or TimingModel()
        self.rows_options = rows_options or tuple(sorted({phys.rows, phys.rows // 2, phys.rows // 4} - {0}, reverse=True))
        self.array_split = array_split
        self.top_k = top_k
        self.backend = backend
        self.cache = {} if cache is None else cache
        self.n_sim = 0  # mappings evaluated on the search set (each on every search chip)
        self._sim_memo: dict = {}
        self._counted: set = set()
        self._wl: dict = {}

    # unsplit partition: the reference
    @property
    def unsplit(self) -> tuple[int, int]:
        return (self.phys.rows, self.phys.rows)

    def workload(self, rows: tuple[int, int]) -> Workload:
        if rows not in self._wl:
            rpa, rpr = rows
            ph = self.phys
            self._wl[rows] = partition_mlp(self.qm.dims, rpa, ph.cols, ph.cols_per_output, ph.extra_cols,
                                           ph.input_bits, None if rpr >= rpa else rpr)
        return self._wl[rows]

    def chip(self, rows: tuple[int, int], seed: int | None = None) -> Chip:
        seed = self.seed if seed is None else seed
        key = ("chip", self.phys.key(), self.backend, seed, rows)
        if key not in self.cache:
            self.cache[key] = build_chip(self.qm, self.workload(rows), self.phys, self.x_calib,
                                         chip_seed=seed, backend=self.backend, predistort_ir=True)
        return self.cache[key]

    def a_ref(self, split: str = "search", seed: int | None = None) -> float:
        """Accuracy of the unsplit partition with no supply drop (placement-independent)."""
        seed = self.seed if seed is None else seed
        key = ("a_ref", self.phys.key(), self.backend, seed, split)
        if key not in self.cache:
            wl = self.workload(self.unsplit)
            x, y = self.data[split]
            if len(wl.blocks) > self.usable_arrays():
                raise ValueError(f"the unsplit partition needs {len(wl.blocks)} arrays; "
                                 f"the hardware offers {self.usable_arrays()}")
            r = evaluate(self.chip(self.unsplit, seed), self.hw, packed(wl), sequential_schedule(wl), x,
                         alpha_mode="none", record_errors=False)
            self.cache[key] = r.accuracy(y)
        return self.cache[key]

    def chip_loss(self, rows, p: Placement, s: Schedule, split: str, seed: int) -> float:
        """A_ref - A_HW on one chip, in percentage points (memoized)."""
        key = (rows, tuple(sorted(p.items())), tuple(tuple(x) for x in s.slots), split, seed)
        if key not in self._sim_memo:
            x, y = self.data[split]
            r = evaluate(self.chip(rows, seed), self.hw, p, s, x, record_errors=False)
            self._sim_memo[key] = self.a_ref(split, seed) - r.accuracy(y)
        return self._sim_memo[key]

    def chip_losses(self, rows, p: Placement, s: Schedule, split: str = "search") -> tuple[float, ...]:
        return tuple(self.chip_loss(rows, p, s, split, k) for k in self.search_seeds)

    def supply_loss(self, rows, p: Placement, s: Schedule, split: str = "search", seed: int | None = None) -> float:
        """Supply loss in percentage points: the worst search chip, or one
        chip if `seed` is given. Search-set evaluations of a new mapping on
        the search chips are counted in n_sim."""
        if seed is not None:
            return self.chip_loss(rows, p, s, split, seed)
        if split == "search":
            key = (rows, tuple(sorted(p.items())), tuple(tuple(x) for x in s.slots))
            if key not in self._counted:
                self._counted.add(key)
                self.n_sim += 1
        return max(self.chip_losses(rows, p, s, split))

    def latency_ns(self, rows, s: Schedule) -> float:
        return 1e9 * self.tm.latency(self.workload(rows), s)

    def usable_arrays(self) -> int:
        return min(self.hw.n_arrays, self.hw.array_budget)


def packed(wl: Workload) -> Placement:
    return {b.id: b.id for b in wl.blocks}


def max_overlap(hw: Hardware, wl: Workload, p: Placement, staggered: bool) -> Schedule:
    return earliest_legal_schedule(hw, wl, p, priority=staggered_priority(wl) if staggered else None)


# ---------------------------------------------------------------- rail score


class RailScore:
    def __init__(self, chip: Chip, hw: Hardware, x_codes: np.ndarray):
        qm, wl = chip.qm, chip.wl
        codes = layer_codes_software(qm, x_codes)
        n = len(wl.reads)
        I = np.empty((x_codes.shape[0], n))
        c = np.empty(n)
        for r in wl.reads:
            bm = chip.blocks[r.block]
            i0, i1 = bm.block.in_range
            x, w = read_input(wl, r.id, codes[bm.block.layer][:, i0:i1], qm.code_max)
            r0, r1 = wl.row_range(r.id)
            I[:, r.id] = hw.v_nom * (x @ bm.g_row[r0:r1])
            c[r.id] = w
        self.wl, self.R, self.v = wl, hw.R, hw.v_nom
        self.c = c
        self.I_mean = I.mean(axis=0)
        self.G = I.T @ I / I.shape[0]  # E[I_j I_k]
        self.block = np.array([r.block for r in wl.reads])

    def arrays(self, p: Placement) -> np.ndarray:
        return np.array([p[b] for b in self.block])

    def slot(self, reads, a: np.ndarray) -> float:
        i = np.asarray(reads)
        return float(np.sum(self.c[i, None] * self.R[np.ix_(a[i], a[i])] * self.G[np.ix_(i, i)]) / self.v)

    def total(self, s: Schedule, p: Placement) -> float:
        a = self.arrays(p)
        return sum(self.slot(t, a) for t in s.slots)

    def cross(self, j: int, others, a: np.ndarray) -> float:
        """Score between read j and `others` in one slot, both directions:
        the drop j suffers from them plus the drop it causes them."""
        k = np.asarray([x for x in others if x != j], dtype=int)
        if k.size == 0:
            return 0.0
        return float(np.sum((self.c[j] + self.c[k]) * self.R[a[j], a[k]] * self.G[j, k]) / self.v)

    def block_matrix(self, s: Schedule) -> np.ndarray:
        """Q[b, b'] with total(s, p) = sum_{b, b'} R[p_b, p_b'] Q[b, b']."""
        nb = int(self.block.max()) + 1
        Q = np.zeros((nb, nb))
        for t in s.slots:
            i = np.asarray(t)
            np.add.at(Q, (self.block[i][:, None], self.block[i][None, :]), self.c[i, None] * self.G[np.ix_(i, i)])
        return Q / self.v


def climb_placement(score: RailScore, s: Schedule, p0: Placement, n_arrays: int, top_k: int,
                    min_gap: float = 0.01):
    """Best-improvement hill climb on the rail score over moves (block to a
    free array) and swaps. Returns up to top_k (score, placement) pairs, best
    first; the climb's end point is first. A placement is returned only if its
    score differs from every one already returned by more than `min_gap`
    (relative): equal scores are mirror images, scores within 1% near-copies."""
    Q = score.block_matrix(s)
    R = score.R
    nb = Q.shape[0]
    f = lambda q: float(np.sum(R[np.ix_(q, q)] * Q))
    pv = np.array([p0[b] for b in range(nb)])
    seen = {tuple(pv): f(pv)}
    cur = seen[tuple(pv)]
    while True:
        occ = {int(a): b for b, a in enumerate(pv)}
        best = None
        for b in range(nb):
            for a in range(n_arrays):
                if a == pv[b]:
                    continue
                q = pv.copy()
                if a in occ:
                    q[occ[a]] = pv[b]
                q[b] = a
                k = tuple(q)
                if k not in seen:
                    seen[k] = f(q)
                if best is None or seen[k] < best[0]:
                    best = (seen[k], q)
        if best is None or best[0] >= cur - 1e-12 * max(abs(cur), 1e-30):
            break
        cur, pv = best
    out, scores = [(cur, tuple(pv))], [cur]
    for k, v in sorted(seen.items(), key=lambda kv: (kv[1], kv[0])):
        if len(out) >= top_k:
            break
        if all(abs(v - u) > min_gap * max(abs(u), 1e-30) for u in scores):
            out.append((v, k))
            scores.append(v)
    return [(v, {b: int(a) for b, a in enumerate(k)}) for v, k in out]


# ---------------------------------------------------------------- serialization


class _Slots:
    """Schedule with stable slot ids, for moves and their undo."""

    def __init__(self, s: Schedule):
        self.ids = list(range(len(s.slots)))
        self.reads = [list(x) for x in s.slots]
        self.next_id = len(self.ids)

    def copy(self) -> "_Slots":
        o = _Slots.__new__(_Slots)
        o.ids, o.reads, o.next_id = list(self.ids), [list(x) for x in self.reads], self.next_id
        return o

    def schedule(self) -> Schedule:
        return Schedule([list(x) for x in self.reads])

    def index(self, sid: int) -> int | None:
        return self.ids.index(sid) if sid in self.ids else None

    def where(self, rid: int) -> int:
        return next(t for t, x in enumerate(self.reads) if rid in x)

    def insert(self, t: int, reads: list[int]) -> int:
        sid = self.next_id
        self.next_id += 1
        self.ids.insert(t, sid)
        self.reads.insert(t, list(reads))
        return sid

    def remove_empty(self):
        keep = [k for k, x in enumerate(self.reads) if x]
        self.ids = [self.ids[k] for k in keep]
        self.reads = [self.reads[k] for k in keep]


def _window(wl: Workload, users: dict, S: _Slots, rid: int) -> tuple[int, int]:
    """Slots strictly between lo and hi keep read rid's dependencies legal."""
    where = {r: t for t, x in enumerate(S.reads) for r in x}
    lo = max((where[d] for d in wl.reads[rid].deps), default=-1)
    hi = min((where[u] for u in users[rid]), default=len(S.reads))
    return lo, hi


def _users(wl: Workload) -> dict[int, list[int]]:
    users = {r.id: [] for r in wl.reads}
    for r in wl.reads:
        for d in r.deps:
            users[d].append(r.id)
    return users


def _best_existing(score: RailScore, a, wl, users, S: _Slots, rid: int, exclude: set[int]):
    """(added score, slot index) of the cheapest legal existing slot for rid."""
    lo, hi = _window(wl, users, S, rid)
    best = None
    for t in range(lo + 1, hi):
        if S.ids[t] in exclude or rid in S.reads[t]:
            continue
        if any(a[x] == a[rid] for x in S.reads[t]):
            continue  # the array is busy in that slot
        cost = score.cross(rid, S.reads[t], a)
        if best is None or cost < best[0]:
            best = (cost, t)
    return best


@dataclass
class Trace:
    lines: list[str] = field(default_factory=list)

    def __call__(self, msg: str):
        self.lines.append(msg)


def serialize(prob: Problem, rows, p: Placement, s0: Schedule, score: RailScore, log: Trace,
              latency_bound: float | None = None):
    """Steps 2 and 3. Returns (schedule, supply loss, feasible). Stops early
    (infeasible) once the latency reaches `latency_bound` (the best feasible
    latency found so far), since the candidate can no longer win."""
    wl = prob.workload(rows)
    users = _users(wl)
    a = score.arrays(p)
    S = _Slots(s0)
    origin: dict[int, int] = {}  # moved read -> slot id it came from (first move only)
    added: list[int] = []
    loss = prob.supply_loss(rows, p, S.schedule())
    moves = 0
    while loss > prob.budget:
        cand = [(score.cross(r, x, a), -r) for x in S.reads if len(x) >= 2 for r in x]
        if not cand:
            log(f"    fully serialized, supply loss {loss:.2f} pp > budget")
            break
        benefit, neg = max(cand)
        rid = -neg
        if benefit <= 1e-15:
            log(f"    no move lowers the rail score (no shared resistance between co-scheduled reads); stop")
            break
        src = S.where(rid)
        origin.setdefault(rid, S.ids[src])
        r = wl.reads[rid]
        dest = _best_existing(score, a, wl, users, S, rid, exclude={S.ids[src]})
        S.reads[src].remove(rid)
        if dest is not None and dest[0] < benefit:
            S.reads[dest[1]].append(rid)
            where = f"existing slot {dest[1]}"
        else:
            _, hi = _window(wl, users, S, rid)
            added.append(S.insert(hi, [rid]))
            where = f"new slot {hi}"
        moves += 1
        lat = prob.latency_ns(rows, S.schedule())
        if latency_bound is not None and lat >= latency_bound:
            log(f"    stop: the next move reaches {lat:.0f} ns >= best feasible {latency_bound:.0f} ns")
            return S.schedule(), loss, False
        loss = prob.supply_loss(rows, p, S.schedule())
        log(f"    move {moves}: read {rid} (block {r.block}, plane {r.plane}) -> {where}; "
            f"{len(S.reads)} slots, {lat:.0f} ns, supply loss {loss:.2f} pp")
    feasible = loss <= prob.budget
    if feasible and added:
        for sid in reversed(added):
            t = S.index(sid)
            if t is None:
                continue
            trial = S.copy()
            ok = True
            for rid in list(trial.reads[t]):
                trial.reads[t].remove(rid)
                home = trial.index(origin.get(rid, -1))
                lo, hi = _window(wl, users, trial, rid)
                if home is not None and lo < home < hi and all(a[x] != a[rid] for x in trial.reads[home]):
                    trial.reads[home].append(rid)
                    continue
                dest = _best_existing(score, a, wl, users, trial, rid, exclude={sid})
                if dest is None:
                    ok = False
                    break
                trial.reads[dest[1]].append(rid)
            if not ok:
                continue
            trial.remove_empty()
            l2 = prob.supply_loss(rows, p, trial.schedule())
            if l2 <= prob.budget:
                S, loss = trial, l2
                log(f"    cleanup: removed an added slot; {len(S.reads)} slots, "
                    f"{prob.latency_ns(rows, S.schedule()):.0f} ns, supply loss {loss:.2f} pp")
    s = S.schedule()
    check(prob.hw, wl, p, s)
    return s, loss, feasible


# ---------------------------------------------------------------- methods


@dataclass
class MapResult:
    method: str
    feasible: bool
    rows: tuple[int, int] | None = None  # (rows_per_array, rows_per_read)
    placement: Placement | None = None
    schedule: Schedule | None = None
    latency_ns: float | None = None
    supply_loss_pp: float | None = None  # search set, worst search chip
    n_sim: int = 0
    log: list[str] = field(default_factory=list)
    candidates: list[dict] = field(default_factory=list)


def row_candidates(prob: Problem) -> list[dict]:
    """Row settings that fit the array budget, fastest max-overlap latency first."""
    out = []
    rpa_options = prob.rows_options if prob.array_split else (prob.phys.rows,)
    for rpa, rpr in itertools.product(rpa_options, prob.rows_options):
        if rpr > rpa:
            continue
        wl = prob.workload((rpa, rpr))
        n = len(wl.blocks)
        entry = {"rows": (rpa, rpr), "n_blocks": n}
        if n > prob.usable_arrays():
            entry["status"] = f"needs {n} arrays, {prob.usable_arrays()} available"
            entry["base_latency_ns"] = None
        else:
            s = max_overlap(prob.hw, wl, packed(wl), staggered=False)
            entry["base_latency_ns"] = prob.latency_ns((rpa, rpr), s)
        out.append(entry)
    fits = [e for e in out if e["base_latency_ns"] is not None]
    fits.sort(key=lambda e: (e["base_latency_ns"], -e["rows"][1], -e["rows"][0]))
    return fits + [e for e in out if e["base_latency_ns"] is None]


def _solve_candidate(prob: Problem, rows, log: Trace, search_placement: bool, choose_order: bool = True,
                     latency_bound: float | None = None):
    wl = prob.workload(rows)
    chip = prob.chip(rows)
    score = RailScore(chip, prob.hw, prob.data["search"][0])
    p = packed(wl)
    s = max_overlap(prob.hw, wl, p, staggered=True)
    if search_placement:
        ranked = climb_placement(score, s, p, prob.usable_arrays(), prob.top_k)
        log(f"    placement: rail score {score.total(s, p):.3g} (packed) -> {ranked[0][0]:.3g} (climb); "
            f"simulating {len(ranked)} placement{'s' if len(ranked) > 1 else ''}")
        best = None
        for k, (v, q) in enumerate(ranked):
            l = prob.supply_loss(rows, q, s)
            if best is None or l < best[0] - 1e-9:
                best = (l, q, k)
        loss, p, k = best
        log(f"    best simulated placement: #{k} (rail score {ranked[k][0]:.3g}), supply loss {loss:.2f} pp")
    if choose_order:
        options = [(prob.supply_loss(rows, p, max_overlap(prob.hw, wl, p, st)), not st, st) for st in (True, False)]
        loss, _, st = min(options)
        s = max_overlap(prob.hw, wl, p, st)
        log(f"    bit-plane order: staggered {options[0][0]:.2f} pp, aligned {options[1][0]:.2f} pp -> "
            f"{'staggered' if st else 'aligned'}")
    else:
        loss = prob.supply_loss(rows, p, s)
    if loss <= prob.budget:
        return p, s, loss, True
    # every read alone sees only its own drop, the least any schedule can give
    # it at this placement: if that already misses the budget, moving reads
    # cannot reach it
    seq = sequential_schedule(wl)
    loss_seq = prob.supply_loss(rows, p, seq)
    if loss_seq > prob.budget:
        log(f"    sequential schedule: supply loss {loss_seq:.2f} pp > budget; skip serialization")
        return p, seq, loss_seq, False
    s, loss, ok = serialize(prob, rows, p, s, score, log, latency_bound)
    return p, s, loss, ok


def full(prob: Problem) -> MapResult:
    log = Trace()
    res = MapResult("full", False, log=log.lines)
    best = None
    for c in row_candidates(prob):
        entry = dict(c)
        res.candidates.append(entry)
        if c["base_latency_ns"] is None:
            log(f"rows {c['rows']}: skipped ({c['status']})")
            continue
        if best is not None and c["base_latency_ns"] >= best.latency_ns:
            entry["status"] = "pruned (max-overlap latency >= best feasible)"
            log(f"rows {c['rows']}: pruned, max-overlap latency {c['base_latency_ns']:.0f} ns "
                f">= best {best.latency_ns:.0f} ns")
            continue
        log(f"rows {c['rows']} (per array, per read): {c['n_blocks']} arrays, "
            f"max-overlap latency {c['base_latency_ns']:.0f} ns")
        p, s, loss, ok = _solve_candidate(prob, c["rows"], log, search_placement=True,
                                          latency_bound=None if best is None else best.latency_ns)
        lat = prob.latency_ns(c["rows"], s)
        entry.update(status="feasible" if ok else "not feasible or not faster", latency_ns=lat, supply_loss_pp=loss)
        log(f"  -> {'feasible' if ok else 'not feasible (or not faster)'}: {lat:.0f} ns, supply loss {loss:.2f} pp")
        if ok and (best is None or lat < best.latency_ns):
            best = MapResult("full", True, c["rows"], p, s, lat, loss)
    if best is not None:
        res.feasible, res.rows, res.placement, res.schedule = True, best.rows, best.placement, best.schedule
        res.latency_ns, res.supply_loss_pp = best.latency_ns, best.supply_loss_pp
    res.n_sim = prob.n_sim
    return res


def serialize_only(prob: Problem) -> MapResult:
    log = Trace()
    rows = prob.unsplit
    log(f"rows {rows}: packed placement, schedule search only")
    p, s, loss, ok = _solve_candidate(prob, rows, log, search_placement=False)
    lat = prob.latency_ns(rows, s)
    return MapResult("serialize_only", ok, rows, p, s, lat, loss, prob.n_sim, log.lines)


def cap_sweep(prob: Problem) -> MapResult:
    log = Trace()
    rows = prob.unsplit
    wl = prob.workload(rows)
    p = packed(wl)
    best = None
    for k in range(len(wl.blocks), 0, -1):
        s = earliest_legal_schedule(prob.hw, wl, p, k)
        lat = prob.latency_ns(rows, s)
        loss = prob.supply_loss(rows, p, s)
        log(f"cap {k}: {s.n_slots} slots, {lat:.0f} ns, supply loss {loss:.2f} pp")
        if loss <= prob.budget and (best is None or lat < best[0]):
            best = (lat, loss, s)
    if best is None:
        return MapResult("cap_sweep", False, rows, p, None, None, None, prob.n_sim, log.lines)
    lat, loss, s = best
    return MapResult("cap_sweep", True, rows, p, s, lat, loss, prob.n_sim, log.lines)


METHODS = {"cap_sweep": cap_sweep, "serialize_only": serialize_only, "full": full}
