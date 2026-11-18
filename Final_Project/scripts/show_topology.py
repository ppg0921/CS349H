"""Print a topology file's expanded supply tree and coupling matrix, to check it.

Usage: python scripts/show_topology.py topologies/4x4.json [--scale 3]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reram_sim.topology import TopologyError, load_topology  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    scale = 1.0
    if "--scale" in args:
        i = args.index("--scale")
        scale = float(args[i + 1])
        args = args[:i] + args[i + 2:]
    if len(args) != 1:
        raise SystemExit(__doc__)
    try:
        print(load_topology(args[0]).describe(scale))
    except TopologyError as e:
        raise SystemExit(f"error: {e}")
