"""ngspice netlists of the shared read supply with toy current-mode arrays.

Circuit per active array a (supply node n_a, conductances G[out, in]):
  * row driver r: VCVS  E   drv_r = (v_row_nom[r] / v_nom) * V(n_a)
                  0-V   Vm  drv_r -> row_r (measures the row current)
                  CCCS  F   draws I(Vm) from n_a to ground, so the driver's
                            supply current equals its output current;
  * cell (r, c):  resistor 1/G[c, r] between row_r and col_c;
  * column c:     0-V source to ground (virtual-ground sense node);
the supply tree: ideal source V_nom at `src`, one resistor per edge (a 0-ohm
edge becomes a 0-V source). SPICE solves the currents and voltages together.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from .hardware import Hardware


def _node(name: str) -> str:
    return "0" if name == "0" else "n_" + re.sub(r"[^A-Za-z0-9_]", "_", name)


def build_netlist(
    hw: Hardware, active: dict[int, tuple[np.ndarray, np.ndarray]]
) -> tuple[str, dict[str, str]]:
    """Return (netlist, probes); `active` maps array id -> (G[out,in], v_rows_nominal)."""
    lines = ["* shared read supply with current-mode arrays"]
    lines.append(f"Vsrc {_node(hw.supply.source)} 0 DC {hw.v_nom:.12g}")
    for k, (p, c, r) in enumerate(hw.supply.edges):
        if r > 0:
            lines.append(f"Rsup{k} {_node(p)} {_node(c)} {r:.12g}")
        else:
            lines.append(f"Vsup{k} {_node(p)} {_node(c)} 0")
    probes: dict[str, str] = {}
    for a, (G, v_rows) in active.items():
        n = _node(hw.arrays[a].node)
        probes[f"v_rail_{a}"] = f"v({n})"
        n_out, n_in = G.shape
        for r in range(n_in):
            gain = float(v_rows[r]) / hw.v_nom
            lines.append(f"Ea{a}r{r} da{a}r{r} 0 {n} 0 {gain:.12g}")
            lines.append(f"Vma{a}r{r} da{a}r{r} ra{a}r{r} 0")
            lines.append(f"Fa{a}r{r} {n} 0 Vma{a}r{r} 1")
            for c in range(n_out):
                if G[c, r] > 0:
                    lines.append(f"Ra{a}r{r}c{c} ra{a}r{r} ca{a}c{c} {1.0 / G[c, r]:.12g}")
        for c in range(n_out):
            lines.append(f"Vca{a}c{c} ca{a}c{c} 0 0")
            probes[f"i_col_{a}_{c}"] = f"i(vca{a}c{c})"
    lines.append(".control")
    lines.append("set numdgt=15")
    lines.append("op")
    for expr in probes.values():
        lines.append(f"print {expr}")
    lines.append(".endc")
    lines.append(".end")
    return "\n".join(lines) + "\n", probes


def ngspice_path() -> str:
    cand = os.path.join(os.path.dirname(sys.executable), "ngspice")
    path = cand if os.path.exists(cand) else shutil.which("ngspice")
    if path is None:
        raise RuntimeError("ngspice not found (install it into the conda env)")
    return path


_NUM = re.compile(r"^\s*(\S+)\s*=\s*([-+0-9.eE]+)\s*$")


def run_netlist(netlist: str) -> dict[str, float]:
    with tempfile.NamedTemporaryFile("w", suffix=".cir", delete=False) as f:
        f.write(netlist)
        path = f.name
    try:
        proc = subprocess.run(
            [ngspice_path(), "-b", path], capture_output=True, text=True, timeout=120
        )
    finally:
        os.unlink(path)
    vals = {}
    for line in proc.stdout.splitlines():
        m = _NUM.match(line)
        if m:
            vals[m.group(1).lower()] = float(m.group(2))
    if not vals:
        raise RuntimeError(f"ngspice produced no results:\n{proc.stdout}\n{proc.stderr}")
    return vals


def simulate(hw: Hardware, active: dict[int, tuple[np.ndarray, np.ndarray]]):
    """Return ({array: rail voltage}, {array: column currents}) from ngspice."""
    netlist, probes = build_netlist(hw, active)
    vals = run_netlist(netlist)
    v_rail = {a: vals[probes[f"v_rail_{a}"].lower()] for a in active}
    i_cols = {
        a: np.array([vals[probes[f"i_col_{a}_{c}"].lower()] for c in range(G.shape[0])])
        for a, (G, _) in active.items()
    }
    return v_rail, i_cols
