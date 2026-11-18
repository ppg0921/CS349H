"""Single-inference latency of a placement/schedule (independent of accuracy).

Model (identical for every method):
  * Slots run in order. Slot t starts when slot t-1 has finished and the
    inputs of all its reads are ready. Every read in a slot takes t_read
    (DAC settling + array settling + ADC conversion; each array has its own
    ADCs), so a slot lasts t_read.
  * Each output partition (layer, out_range) has a digital accumulator that
    adds incoming partial sums one at a time, t_acc each, in arrival order.
    Partials that finish in the same slot queue behind each other.
  * When a partition's last partial is added, bias + ReLU + requantization
    take t_post; the partition's values are then ready for consumers.
  * Latency = time at which the last output partition of the network is ready.
Inter-array communication, memory traffic and interconnect contention are not
modelled (proposal Sec. 4, "Scope of Chip-Level Scheduling").
"""

from __future__ import annotations

from dataclasses import dataclass

from .workload import Schedule, Workload


@dataclass(frozen=True)
class TimingModel:
    t_read: float = 100e-9
    t_acc: float = 5e-9
    t_post: float = 10e-9

    def latency(self, wl: Workload, s: Schedule) -> float:
        return self.trace(wl, s)["latency"]

    def trace(self, wl: Workload, s: Schedule) -> dict:
        part_of = {r.id: (wl.blocks[r.block].layer, wl.blocks[r.block].out_range) for r in wl.reads}
        n_partials: dict = {}
        for k in part_of.values():
            n_partials[k] = n_partials.get(k, 0) + 1
        acc_free = {k: 0.0 for k in n_partials}  # accumulator busy-until time
        added = {k: 0 for k in n_partials}
        ready: dict = {}  # partition -> ready time
        prev_end = 0.0
        slot_start = []
        for slot in s.slots:
            dep_ready = 0.0
            for rid in slot:
                for d in wl.reads[rid].deps:
                    pk = part_of[d]
                    if pk not in ready:
                        raise ValueError(f"read {rid} scheduled before partition {pk} is complete")
                    dep_ready = max(dep_ready, ready[pk])
            start = max(prev_end, dep_ready)
            end = start + self.t_read
            slot_start.append(start)
            for rid in sorted(slot):
                pk = part_of[rid]
                acc_free[pk] = max(acc_free[pk], end) + self.t_acc
                added[pk] += 1
                if added[pk] == n_partials[pk]:
                    ready[pk] = acc_free[pk] + self.t_post
            prev_end = end
        last = wl.n_layers - 1
        latency = max(t for (layer, _), t in ready.items() if layer == last)
        return {"latency": latency, "slot_start": slot_start, "partition_ready": ready}
