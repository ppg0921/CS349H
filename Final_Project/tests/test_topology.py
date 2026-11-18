"""User topology files (JSON supply trees)."""

import glob
import os

import numpy as np
import pytest

from reram_sim.hardware import branched_chain
from reram_sim.physics import ArrayPhysics
from reram_sim.topology import TopologyError, load_topology, parse_topology

TOPO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "topologies")


def spec(supplies, rows=16, cols=16):
    return {"array": {"rows": rows, "cols": cols}, "supplies": supplies}


@pytest.mark.parametrize("name,nb,per", [("4x4", 4, 4), ("2x8", 2, 8)])
@pytest.mark.parametrize("scale", [0.1, 1.0, 3.0])
def test_example_files_reproduce_the_branched_chain(name, nb, per, scale):
    t = load_topology(os.path.join(TOPO_DIR, f"{name}.json"))
    r0 = 0.01 * scale
    ref = branched_chain(nb, per, r0, r0, r0 / 4, 128, 128, 0.2).R
    assert t.n_arrays == nb * per
    assert np.allclose(t.coupling(scale), ref, rtol=0, atol=1e-15)


def test_independent_supplies_do_not_couple():
    t = load_topology(os.path.join(TOPO_DIR, "4x4_independent.json"))
    R = t.coupling()
    assert np.allclose(R, branched_chain(4, 4, 0.0, 0.01, 0.0025, 128, 128, 0.2).R, atol=1e-15)
    sup = np.arange(16) // 4
    assert np.all(R[sup[:, None] != sup[None, :]] == 0)
    s16 = load_topology(os.path.join(TOPO_DIR, "16_supplies.json")).coupling()
    assert np.allclose(s16, 0.01 * np.eye(16), atol=1e-15)


def test_star_chain_and_explicit_nodes():
    t = parse_topology(spec([
        {"name": "hub", "r": 0.5, "star": {"n": 3, "r_leg": 0.1}},
        {"name": "x", "r": 1.0, "array": True, "children": [
            {"name": "y", "r": 0.2, "array": True},
            {"name": "z", "r": 0.3, "chain": {"n": 2, "r_tap": 0.05}},
        ]},
    ]))
    assert t.array_nodes == ("hub.0", "hub.1", "hub.2", "x", "y", "z", "z.1")
    R = t.coupling()
    assert np.allclose(R[:3, :3], 0.5 + 0.1 * np.eye(3))  # legs share only the hub feed
    assert np.all(R[:3, 3:] == 0)  # different supplies
    assert R[3, 3] == pytest.approx(1.0) and R[4, 4] == pytest.approx(1.2)
    assert R[3, 4] == pytest.approx(1.0)  # y draws through x's feed
    assert R[5, 6] == pytest.approx(1.3) and R[6, 6] == pytest.approx(1.35)
    assert R[4, 5] == pytest.approx(1.0)


def test_hardware_uses_the_encoding_columns_and_rail():
    t = parse_topology({**spec([{"name": "a", "r": 0.1, "chain": {"n": 2, "r_tap": 0.1}}]), "v_read": 0.3})
    phys = t.physics("offset_unit", headroom_s=0.9)
    assert (phys.rows, phys.cols, phys.v_read) == (16, 16, 0.3)
    assert phys.g_top == pytest.approx(phys.g_min + 0.9 * (phys.g_max - phys.g_min))
    hw = t.hardware(phys, scale=2.0)
    assert [a.cols for a in hw.arrays] == [17, 17]  # unit column added
    assert hw.v_nom == 0.3 and np.allclose(hw.R, [[0.2, 0.2], [0.2, 0.4]])
    with pytest.raises(TopologyError, match="topology arrays are 16x16"):
        t.hardware(ArrayPhysics())


@pytest.mark.parametrize("bad,msg", [
    (spec([{"name": "a", "r": 1, "chidren": []}]), "unknown key"),
    (spec([{"name": "a", "r": 1, "array": True}, {"name": "a", "r": 1, "array": True}]), "used twice"),
    (spec([{"name": "a", "r": -1, "array": True}]), "must be a number >= 0"),
    (spec([{"name": "a", "r": 1, "chain": {"n": 2, "r_tap": 0.1}, "children": []}]), "use one of"),
    (spec([{"name": "a", "r": 1, "chain": {"n": 0, "r_tap": 0.1}}]), "integer >= 1"),
    (spec([{"name": "a", "r": 1, "star": {"n": 2}}]), "needs exactly"),
    (spec([{"name": "a", "r": 1}]), "no arrays"),
    (spec([{"name": "a", "r": 1, "array": 3}]), "must be true"),
    (spec([{"name": "a", "array": True}]), "missing \"r\""),
    (spec([{"name": "a", "r": 1, "chain": {"n": 2, "r_tap": 0.1}}, {"name": "a.1", "r": 1, "array": True}]), "used twice"),
    ({"array": {"rows": 16}, "supplies": []}, "\"array\" must be"),
    ({**spec([{"name": "a", "r": 1, "array": True}]), "suplies": []}, "unknown top-level"),
])
def test_invalid_files_are_rejected_with_a_reason(bad, msg):
    with pytest.raises(TopologyError, match=msg):
        parse_topology(bad)


def test_every_example_file_loads_and_describes():
    files = sorted(glob.glob(os.path.join(TOPO_DIR, "*.json")))
    assert len(files) >= 4
    for f in files:
        t = load_topology(f)
        text = t.describe(scale=0.3)
        assert f"[array {t.n_arrays - 1}]" in text and "coupling resistance" in text
