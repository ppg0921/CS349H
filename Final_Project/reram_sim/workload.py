"""Workload (weight blocks and reads), placement, schedule, and legality checks.

Prototype rules (plan Step 1):
  * fixed blocks, one resident block per physical array;
  * one read per block multiplication (multi-level inputs), or, with
    bit-serial inputs and/or row groups, one read per (block, input bit plane,
    row group); all reads of a block use its array;
  * at most one read per array per slot (an array's rows carry one voltage
    pattern at a time, so two reads of one array cannot share a slot);
  * a read may start only after every read it depends on has finished in an
    earlier slot (its conversion and partial-sum accumulation are complete).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .hardware import Hardware


@dataclass(frozen=True)
class Block:
    id: int
    layer: int
    in_range: tuple[int, int]  # [start, stop) over the layer's input index
    out_range: tuple[int, int]  # [start, stop) over the layer's output index
    phys_rows: int  # physical rows occupied
    phys_cols: int  # physical columns occupied (incl. signed encoding)
    name: str = ""

    @property
    def n_in(self) -> int:
        return self.in_range[1] - self.in_range[0]

    @property
    def n_out(self) -> int:
        return self.out_range[1] - self.out_range[0]


@dataclass(frozen=True)
class Read:
    id: int
    block: int
    deps: tuple[int, ...] = ()  # read ids that must finish in earlier slots
    plane: int | None = None  # input bit applied (bit-serial); None = multi-level
    rows: tuple[int, int] | None = None  # enabled rows [start, stop) within the block; None = all


@dataclass
class Workload:
    blocks: list[Block]
    reads: list[Read]
    # physical arrays one block consumes; differential column pairs inside one
    # array keep this at 1, a two-array differential encoding would make it 2
    arrays_per_block: int = 1

    def __post_init__(self):
        if [b.id for b in self.blocks] != list(range(len(self.blocks))):
            raise ValueError("block ids must be 0..n-1 in order")
        if [r.id for r in self.reads] != list(range(len(self.reads))):
            raise ValueError("read ids must be 0..n-1 in order")

    @property
    def n_layers(self) -> int:
        return 1 + max(b.layer for b in self.blocks)

    def reads_of_layer(self, layer: int) -> list[int]:
        return [r.id for r in self.reads if self.blocks[r.block].layer == layer]

    def reads_of_block(self, block: int) -> list[int]:
        return [r.id for r in self.reads if r.block == block]

    def row_range(self, rid: int) -> tuple[int, int]:
        """Enabled rows of a read, local to its block."""
        r = self.reads[rid]
        return r.rows if r.rows is not None else (0, self.blocks[r.block].n_in)


Placement = dict[int, int]  # block id -> physical array id


@dataclass
class Schedule:
    slots: list[list[int]] = field(default_factory=list)  # read ids per slot

    @property
    def n_slots(self) -> int:
        return len(self.slots)

    def slot_of(self) -> dict[int, int]:
        return {rid: t for t, slot in enumerate(self.slots) for rid in slot}

    def copy(self) -> "Schedule":
        return Schedule([list(s) for s in self.slots])


class IllegalMapping(ValueError):
    pass


def check_placement(hw: Hardware, wl: Workload, p: Placement) -> list[str]:
    errs = []
    if set(p) != {b.id for b in wl.blocks}:
        errs.append("placement must assign every block exactly once")
    used = list(p.values())
    if len(set(used)) != len(used):
        errs.append("two blocks share a physical array")
    if len(used) * wl.arrays_per_block > hw.array_budget:
        errs.append(
            f"mapping uses {len(used) * wl.arrays_per_block} arrays, "
            f"budget is {hw.array_budget}"
        )
    for bid, aid in p.items():
        if not 0 <= aid < hw.n_arrays:
            errs.append(f"block {bid} placed on unknown array {aid}")
            continue
        b, a = wl.blocks[bid], hw.arrays[aid]
        if b.phys_rows > a.rows or b.phys_cols > a.cols:
            errs.append(
                f"block {bid} ({b.phys_rows}x{b.phys_cols}) does not fit "
                f"array {aid} ({a.rows}x{a.cols})"
            )
    return errs


def check_schedule(hw: Hardware, wl: Workload, p: Placement, s: Schedule) -> list[str]:
    errs = []
    seen = [rid for slot in s.slots for rid in slot]
    if sorted(seen) != list(range(len(wl.reads))):
        errs.append("every read must be scheduled exactly once")
    slot_of = s.slot_of()
    for t, slot in enumerate(s.slots):
        if not slot:
            errs.append(f"slot {t} is empty")
        arrays = [p[wl.reads[r].block] for r in slot if r < len(wl.reads)]
        if len(set(arrays)) != len(arrays):
            errs.append(f"slot {t} reads one array more than once")
        if hw.max_concurrent_reads is not None and len(slot) > hw.max_concurrent_reads:
            errs.append(f"slot {t} exceeds the concurrency cap")
    for r in wl.reads:
        for d in r.deps:
            if r.id in slot_of and d in slot_of and slot_of[d] >= slot_of[r.id]:
                errs.append(f"read {r.id} runs before its dependency {d} finishes")
    return errs


def check(hw: Hardware, wl: Workload, p: Placement, s: Schedule | None = None) -> None:
    errs = check_placement(hw, wl, p)
    if s is not None and not errs:
        errs += check_schedule(hw, wl, p, s)
    if errs:
        raise IllegalMapping("; ".join(errs))


def move_block(p: Placement, block: int, array: int) -> Placement:
    """Move `block` to `array`; if that array is occupied, swap the two blocks."""
    out = dict(p)
    occupant = next((b for b, a in p.items() if a == array), None)
    if occupant is not None and occupant != block:
        out[occupant] = p[block]
    out[block] = array
    return out


def topo_order(wl: Workload) -> list[int]:
    indeg = {r.id: len(r.deps) for r in wl.reads}
    users: dict[int, list[int]] = {r.id: [] for r in wl.reads}
    for r in wl.reads:
        for d in r.deps:
            users[d].append(r.id)
    ready = sorted(r for r, k in indeg.items() if k == 0)
    order = []
    while ready:
        r = ready.pop(0)
        order.append(r)
        for u in users[r]:
            indeg[u] -= 1
            if indeg[u] == 0:
                ready.append(u)
        ready.sort()
    if len(order) != len(wl.reads):
        raise IllegalMapping("read dependencies contain a cycle")
    return order


def sequential_schedule(wl: Workload) -> Schedule:
    """One read per slot, in dependency (then id) order: the reference schedule."""
    return Schedule([[r] for r in topo_order(wl)])


def earliest_legal_schedule(
    hw: Hardware,
    wl: Workload,
    p: Placement,
    max_concurrent: int | None = None,
    priority: list[int] | None = None,
) -> Schedule:
    """Start each read in the first slot after its dependencies finish, subject
    to one read per array per slot and an optional concurrency cap. Reads are
    considered in dependency order with ids as the deterministic tie-break, or
    in `priority` order (a dependency-respecting permutation of all reads)."""
    cap = max_concurrent
    if hw.max_concurrent_reads is not None:
        cap = hw.max_concurrent_reads if cap is None else min(cap, hw.max_concurrent_reads)
    order = topo_order(wl) if priority is None else list(priority)
    if priority is not None:
        if sorted(order) != list(range(len(wl.reads))):
            raise IllegalMapping("priority must list every read exactly once")
        pos = {r: i for i, r in enumerate(order)}
        if any(pos[d] > pos[r.id] for r in wl.reads for d in r.deps):
            raise IllegalMapping("priority places a read before one of its dependencies")
    slot_of: dict[int, int] = {}
    slots: list[list[int]] = []
    for rid in order:
        r = wl.reads[rid]
        t = 1 + max((slot_of[d] for d in r.deps), default=-1)
        arr = p[r.block]
        while True:
            if t == len(slots):
                slots.append([])
            busy = {p[wl.reads[x].block] for x in slots[t]}
            if arr not in busy and (cap is None or len(slots[t]) < cap):
                break
            t += 1
        slots[t].append(rid)
        slot_of[rid] = t
    return Schedule(slots)


def staggered_priority(wl: Workload) -> list[int]:
    """Read order that rotates each block's bit-plane sequence by its index in
    the layer, so that under earliest-legal scheduling co-scheduled blocks
    apply different input bits (e.g. one block's MSB plane next to another's
    LSB plane) instead of the same bit in every slot."""
    order = []
    for layer in range(wl.n_layers):
        blocks = [b.id for b in wl.blocks if b.layer == layer]
        for j, bid in enumerate(blocks):
            rids = wl.reads_of_block(bid)
            planes = sorted({wl.reads[r].plane for r in rids if wl.reads[r].plane is not None})
            if len(planes) < 2:
                order += rids
                continue
            per_plane = len(rids) // len(planes)  # row groups per plane
            k = (j % len(planes)) * per_plane
            order += rids[k:] + rids[:k]
    return order


def partition_mlp(
    layer_dims: list[int],
    array_rows: int,
    array_cols: int,
    cols_per_output: int = 2,
    extra_cols: int = 0,
    input_bits: int | None = None,
    rows_per_read: int | None = None,
) -> Workload:
    """Fixed partition of an MLP into array-sized blocks and their reads.

    Layer l maps an input of size layer_dims[l] to layer_dims[l+1] outputs.
    Each output uses `cols_per_output` physical columns (2 = differential pair,
    1 = offset encoding); `extra_cols` columns per array are added (1 = unit
    column). `input_bits` set: bit-serial reads, one per input bit plane;
    `rows_per_read` set: each read enables at most that many rows of its block.
    A block's reads are ordered plane-major (LSB first), then by row group.
    A layer-l read depends on every layer-(l-1) read whose outputs it consumes.
    """
    blocks: list[Block] = []
    reads: list[Read] = []
    out_per_block = array_cols // cols_per_output
    planes = list(range(input_bits)) if input_bits else [None]
    prev_reads: list[tuple[int, tuple[int, int]]] = []  # (read id, out_range)
    for layer in range(len(layer_dims) - 1):
        n_in, n_out = layer_dims[layer], layer_dims[layer + 1]
        cur = []
        for i0 in range(0, n_in, array_rows):
            for o0 in range(0, n_out, out_per_block):
                ir = (i0, min(i0 + array_rows, n_in))
                orr = (o0, min(o0 + out_per_block, n_out))
                bid = len(blocks)
                blocks.append(
                    Block(
                        id=bid,
                        layer=layer,
                        in_range=ir,
                        out_range=orr,
                        phys_rows=ir[1] - ir[0],
                        phys_cols=(orr[1] - orr[0]) * cols_per_output + extra_cols,
                        name=f"L{layer}_i{i0 // array_rows}_o{o0 // out_per_block}",
                    )
                )
                deps = tuple(
                    rid for rid, prr in prev_reads if prr[0] < ir[1] and ir[0] < prr[1]
                )
                n_rows = ir[1] - ir[0]
                step = rows_per_read or n_rows
                groups = [(g, min(g + step, n_rows)) for g in range(0, n_rows, step)]
                for b in planes:
                    for g in groups:
                        rid = len(reads)
                        reads.append(Read(id=rid, block=bid, deps=deps, plane=b,
                                          rows=g if rows_per_read else None))
                        cur.append((rid, orr))
        prev_reads = cur
    return Workload(blocks, reads)
