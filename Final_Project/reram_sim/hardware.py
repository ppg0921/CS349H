"""Hardware description: physical arrays and the resistive read-supply network.

Units: volts, amperes, ohms, siemens throughout.

The read supply is an ideal voltage source feeding a tree of resistive edges.
Each physical array's input drivers draw current from one node of that tree.
For a tree, the coupling resistance R[i, j] between arrays i and j is the total
resistance of the edges shared by the source-to-i and source-to-j paths, so a
current I_j drawn at array j lowers the rail at array i by R[i, j] * I_j.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class PhysicalArray:
    id: int
    rows: int
    cols: int
    node: str  # supply node that feeds this array's input drivers


@dataclass
class SupplyNetwork:
    """A tree of resistive edges rooted at an ideal source node."""

    source: str = "src"
    # child node -> (parent node, edge resistance in ohms)
    parent: dict[str, tuple[str, float]] = field(default_factory=dict)

    def add_edge(self, parent: str, child: str, ohms: float) -> None:
        if ohms < 0:
            raise ValueError(f"edge {parent}->{child} has negative resistance")
        if child == self.source or child in self.parent:
            raise ValueError(f"node {child} already has a parent")
        if parent != self.source and parent not in self.parent:
            raise ValueError(f"parent node {parent} is not connected to the source")
        self.parent[child] = (parent, float(ohms))

    @property
    def nodes(self) -> list[str]:
        return [self.source, *self.parent]

    @property
    def edges(self) -> list[tuple[str, str, float]]:
        return [(p, c, r) for c, (p, r) in self.parent.items()]

    def path(self, node: str) -> list[tuple[str, float]]:
        """Edges (identified by child node) from the source to `node`."""
        out = []
        while node != self.source:
            if node not in self.parent:
                raise KeyError(f"node {node} is not in the supply network")
            p, r = self.parent[node]
            out.append((node, r))
            node = p
        return out[::-1]

    def coupling_matrix(self, nodes: list[str]) -> np.ndarray:
        """R[i, j] = resistance shared by the source paths of nodes i and j."""
        paths = [dict(self.path(n)) for n in nodes]
        n = len(nodes)
        R = np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                shared = paths[i].keys() & paths[j].keys()
                R[i, j] = R[j, i] = sum(paths[i][e] for e in shared)
        return R

    def transfer_resistance(self, nodes: list[str]) -> np.ndarray:
        """Coupling matrix from nodal analysis (inverse reduced Laplacian).

        Independent check of `coupling_matrix`; requires every edge to have
        positive resistance.
        """
        idx = {n: k for k, n in enumerate(self.parent)}  # source is the reference
        L = np.zeros((len(idx), len(idx)))
        for p, c, r in self.edges:
            if r <= 0:
                raise ValueError("transfer_resistance needs positive edge resistances")
            g = 1.0 / r
            ci = idx[c]
            L[ci, ci] += g
            if p != self.source:
                pi = idx[p]
                L[pi, pi] += g
                L[ci, pi] -= g
                L[pi, ci] -= g
        Z = np.linalg.inv(L)
        sel = [idx[n] for n in nodes]
        return Z[np.ix_(sel, sel)]

    def scaled(self, factor: float) -> "SupplyNetwork":
        out = SupplyNetwork(self.source)
        for p, c, r in self.edges:
            out.add_edge(p, c, r * factor)
        return out


@dataclass
class Hardware:
    arrays: list[PhysicalArray]
    supply: SupplyNetwork
    v_nom: float  # nominal read-supply voltage
    array_budget: int | None = None  # max arrays a mapping may occupy
    max_concurrent_reads: int | None = None  # hardware cap per slot (None = no cap)
    warn_drop_frac: float = 0.02  # first-order error ~ drop fraction (Step 3.2)
    invalid_drop_frac: float = 0.5  # rail outside the valid operating range

    def __post_init__(self):
        ids = [a.id for a in self.arrays]
        if ids != list(range(len(ids))):
            raise ValueError("array ids must be 0..n-1 in order")
        for a in self.arrays:
            if a.node not in self.supply.nodes:
                raise ValueError(f"array {a.id} uses unknown supply node {a.node}")
        if self.array_budget is None:
            self.array_budget = len(self.arrays)

    @property
    def n_arrays(self) -> int:
        return len(self.arrays)

    @cached_property
    def R(self) -> np.ndarray:
        """Coupling resistance matrix over physical arrays (ohms)."""
        return self.supply.coupling_matrix([a.node for a in self.arrays])

    def with_supply_scale(self, factor: float) -> "Hardware":
        return Hardware(
            arrays=self.arrays,
            supply=self.supply.scaled(factor),
            v_nom=self.v_nom,
            array_budget=self.array_budget,
            max_concurrent_reads=self.max_concurrent_reads,
            warn_drop_frac=self.warn_drop_frac,
            invalid_drop_frac=self.invalid_drop_frac,
        )


def branched_chain(
    n_branches: int,
    arrays_per_branch: int,
    r_trunk: float,
    r_branch: float,
    r_tap: float,
    rows: int,
    cols: int,
    v_nom: float,
    **hw_kwargs,
) -> Hardware:
    """Source -> trunk -> K branches; each branch is a chain of array taps.

    Branch b's first tap is r_branch from the trunk node; each further tap adds
    r_tap. r_tap = 0 collapses a branch to one node (a star); n_branches = 1
    puts every array on one shared wire (common trunk). Array ids are
    branch-major: id = b * arrays_per_branch + k, with k = 0 nearest the trunk.
    """
    net = SupplyNetwork()
    net.add_edge(net.source, "T", r_trunk)
    arrays = []
    for b in range(n_branches):
        prev = "T"
        for k in range(arrays_per_branch):
            node = f"b{b}_t{k}"
            net.add_edge(prev, node, r_branch if k == 0 else r_tap)
            arrays.append(PhysicalArray(len(arrays), rows, cols, node))
            prev = node
    return Hardware(arrays=arrays, supply=net, v_nom=v_nom, **hw_kwargs)


def array_label(hw: Hardware, array_id: int) -> str:
    return hw.arrays[array_id].node
