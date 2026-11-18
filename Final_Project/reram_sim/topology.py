"""User-specified chip topology: arrays and the read-supply tree, from JSON.

File format (one array size per chip; resistances in ohms):

  {
    "name": "4x4",                        optional (default: file name)
    "description": "...",                 optional, ignored
    "v_read": 0.2,                        optional nominal read rail, volts
    "array": {"rows": 128, "cols": 128},  weight columns per array; an
                                          offset_unit encoding adds its unit column
    "supplies": [ <node>, ... ]           each entry hangs off the ideal source
  }

  <node> = {
    "name": "A",                          unique
    "r": 0.01,                            ohms from the parent node (>= 0)
    "array": true,                        optional: an array draws its read
                                          current at this node
    "children": [ <node>, ... ],          optional
    "chain": {"n": 4, "r_tap": 0.0025},   shorthand: n arrays tapped along one
                                          wire; the first at this node, each
                                          next one r_tap further (A, A.1, A.2..)
    "star":  {"n": 4, "r_leg": 0.0025}    shorthand: n arrays, each on its own
                                          leg r_leg from this node (A.0, A.1..)
  }

A node uses either "chain", "star", or "array"/"children". Entries of
"supplies" share no resistance with each other, so arrays under different
entries do not affect each other's rail (independent supplies); arrays under
one entry share the resistance of their common path (R[i, j] in hardware.py).
Arrays are numbered 0..n-1 in the order they appear (depth first).

`Topology.hardware(phys, scale)` multiplies every resistance by `scale`, so a
resistance sweep can reuse one file.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace

import numpy as np

from .hardware import Hardware, PhysicalArray, SupplyNetwork
from .physics import ArrayPhysics

_TOP_KEYS = {"name", "description", "v_read", "array", "supplies"}
_NODE_KEYS = {"name", "r", "array", "children", "chain", "star"}


class TopologyError(ValueError):
    pass


@dataclass(frozen=True)
class Topology:
    name: str
    rows: int
    cols: int
    v_read: float
    edges: tuple[tuple[str, str, float], ...]  # (parent, child, ohms), parents first
    array_nodes: tuple[str, ...]  # supply node of array 0, 1, ...

    @property
    def n_arrays(self) -> int:
        return len(self.array_nodes)

    def network(self, scale: float = 1.0) -> SupplyNetwork:
        net = SupplyNetwork()
        for p, c, r in self.edges:
            net.add_edge(p, c, r * scale)
        return net

    def physics(self, encoding: str, headroom_s: float = 1.0, **kw) -> ArrayPhysics:
        """Array physics with this chip's array size and read rail."""
        base = ArrayPhysics(rows=self.rows, cols=self.cols, v_read=self.v_read, encoding=encoding, **kw)
        if headroom_s == 1.0:
            return base
        return replace(base, g_top=base.g_min + headroom_s * (base.g_max - base.g_min))

    def hardware(self, phys: ArrayPhysics, scale: float = 1.0, **hw_kwargs) -> Hardware:
        if (phys.rows, phys.cols) != (self.rows, self.cols):
            raise TopologyError(
                f"physics is {phys.rows}x{phys.cols}, topology arrays are {self.rows}x{self.cols}")
        arrays = [PhysicalArray(i, phys.rows, phys.physical_cols, n) for i, n in enumerate(self.array_nodes)]
        return Hardware(arrays=arrays, supply=self.network(scale), v_nom=phys.v_read, **hw_kwargs)

    def coupling(self, scale: float = 1.0) -> np.ndarray:
        return self.network(scale).coupling_matrix(list(self.array_nodes))

    def describe(self, scale: float = 1.0) -> str:
        """The expanded tree with array ids, and the coupling matrix in milliohms."""
        children: dict[str, list[tuple[str, float]]] = {}
        for p, c, r in self.edges:
            children.setdefault(p, []).append((c, r * scale))
        aid = {n: i for i, n in enumerate(self.array_nodes)}
        lines = [f"{self.name}: {self.n_arrays} arrays of {self.rows}x{self.cols}, "
                 f"v_read {self.v_read} V, resistance scale {scale:g}",
                 "source (ideal)"]

        def walk(node, prefix):
            kids = children.get(node, [])
            for k, (c, r) in enumerate(kids):
                last = k == len(kids) - 1
                tag = f"  [array {aid[c]}]" if c in aid else ""
                lines.append(f"{prefix}{'`-' if last else '|-'} {c}  {1e3 * r:g} mOhm{tag}")
                walk(c, prefix + ("   " if last else "|  "))

        walk("src", "")
        R = 1e3 * self.coupling(scale)
        lines.append("coupling resistance R[i, j] (mOhm):")
        w = max(6, len(f"{R.max():.2f}") + 1)
        lines.append("      " + "".join(f"{j:>{w}d}" for j in range(self.n_arrays)))
        for i in range(self.n_arrays):
            lines.append(f"{i:>5d} " + "".join(f"{v:>{w}.2f}" for v in R[i]))
        return "\n".join(lines)


def _num(v, where, what, minimum=0.0, integer=False):
    ok = isinstance(v, int) if integer else isinstance(v, (int, float))
    if isinstance(v, bool) or not ok or v < minimum:
        kind = "an integer" if integer else "a number"
        raise TopologyError(f"{where}: {what} must be {kind} >= {minimum:g}, got {v!r}")
    return int(v) if integer else float(v)


def _parse_node(node, parent, where, edges, arrays, names):
    if not isinstance(node, dict):
        raise TopologyError(f"{where}: a node must be an object")
    unknown = set(node) - _NODE_KEYS
    if unknown:
        raise TopologyError(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(_NODE_KEYS)}")
    name = node.get("name")
    if not isinstance(name, str) or not name:
        raise TopologyError(f"{where}: every node needs a non-empty \"name\"")
    if "r" not in node:
        raise TopologyError(f"{where} ({name}): missing \"r\" (ohms from the parent node)")
    r = _num(node["r"], f"{where} ({name})", "r")
    shorthand = [k for k in ("chain", "star") if k in node]
    if len(shorthand) > 1 or (shorthand and ("array" in node or "children" in node)):
        raise TopologyError(f"{where} ({name}): use one of \"chain\", \"star\", or \"array\"/\"children\"")

    def add(child, p, ohms):
        if child in names or child == "src":
            raise TopologyError(f"{where}: node name {child!r} is used twice (or is reserved)")
        names.add(child)
        edges.append((p, child, ohms))

    add(name, parent, r)
    here = f"{where} ({name})"
    if shorthand:
        kind = shorthand[0]
        spec = node[kind]
        key = "r_tap" if kind == "chain" else "r_leg"
        if not isinstance(spec, dict) or set(spec) != {"n", key}:
            raise TopologyError(f"{here}: \"{kind}\" needs exactly {{\"n\", \"{key}\"}}")
        n = _num(spec["n"], here, f"{kind}.n", 1, integer=True)
        rr = _num(spec[key], here, f"{kind}.{key}")
        if kind == "chain":
            arrays.append(name)
            prev = name
            for k in range(1, n):
                add(f"{name}.{k}", prev, rr)
                arrays.append(f"{name}.{k}")
                prev = f"{name}.{k}"
        else:
            for k in range(n):
                add(f"{name}.{k}", name, rr)
                arrays.append(f"{name}.{k}")
        return
    if "array" in node:
        if node["array"] is not True:
            raise TopologyError(f"{here}: \"array\" must be true (sizes are set once in \"array\" at the top)")
        arrays.append(name)
    kids = node.get("children", [])
    if not isinstance(kids, list):
        raise TopologyError(f"{here}: \"children\" must be a list")
    for k, c in enumerate(kids):
        _parse_node(c, name, f"{where}.children[{k}]", edges, arrays, names)


def parse_topology(spec: dict, name: str = "topology") -> Topology:
    if not isinstance(spec, dict):
        raise TopologyError("the topology must be a JSON object")
    unknown = set(spec) - _TOP_KEYS
    if unknown:
        raise TopologyError(f"unknown top-level key(s) {sorted(unknown)}; allowed: {sorted(_TOP_KEYS)}")
    arr = spec.get("array")
    if not isinstance(arr, dict) or set(arr) != {"rows", "cols"}:
        raise TopologyError("\"array\" must be {\"rows\": int, \"cols\": int}")
    rows = _num(arr["rows"], "array", "rows", 1, integer=True)
    cols = _num(arr["cols"], "array", "cols", 1, integer=True)
    v_read = _num(spec.get("v_read", 0.2), "top level", "v_read", 1e-12)
    sup = spec.get("supplies")
    if not isinstance(sup, list) or not sup:
        raise TopologyError("\"supplies\" must be a non-empty list of nodes")
    edges, arrays, names = [], [], set()
    for k, node in enumerate(sup):
        _parse_node(node, "src", f"supplies[{k}]", edges, arrays, names)
    if not arrays:
        raise TopologyError("the topology has no arrays (mark nodes with \"array\": true, or use chain/star)")
    return Topology(spec.get("name", name), rows, cols, v_read, tuple(edges), tuple(arrays))


def load_topology(path: str) -> Topology:
    with open(path) as f:
        try:
            spec = json.load(f)
        except json.JSONDecodeError as e:
            raise TopologyError(f"{path}: not valid JSON ({e})") from None
    return parse_topology(spec, os.path.splitext(os.path.basename(path))[0])
