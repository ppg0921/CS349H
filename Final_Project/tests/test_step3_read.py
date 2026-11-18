import numpy as np
import pytest

from reram_sim import spice
from reram_sim.toy import (
    FIXTURE_ADC, fixture_cases, fixture_data, fixture_feasible, fixture_hardware,
    fixture_workload, run_toy,
)


def _run(name, mode="first_order"):
    p, s = fixture_cases()[name]
    return run_toy(fixture_hardware(), fixture_workload(), p, s, fixture_data(), FIXTURE_ADC, mode)


def test_nominal_column_current_is_100uA():
    d = fixture_data()[0]
    assert np.allclose(d.column_currents(), 100e-6)
    assert d.i_load_nominal == pytest.approx(200e-6)


@pytest.mark.parametrize(
    "name, err, feasible",
    [("sequential", 0.005, True), ("concurrent_diff_branch", 0.006, True),
     ("concurrent_same_branch", 0.010, False)],
)
def test_fixture_current_error_limit(name, err, feasible):
    res = _run(name)
    for r in res:
        assert r.rel_current_error == pytest.approx(err, rel=1e-9)
    assert fixture_feasible(res) is feasible


def test_fixture_adc_codes():
    codes = {n: sorted({int(c) for r in _run(n) for c in r.codes}) for n in fixture_cases()}
    assert codes["sequential"] == [796]
    assert codes["concurrent_diff_branch"] == [795]
    assert codes["concurrent_same_branch"] == [792]
    assert all(int(c) == 800 for r in _run("sequential") for c in r.codes_nominal)


def test_exact_rail_matches_ngspice():
    hw = fixture_hardware()
    data = fixture_data()
    for placement in ([0, 1], [0, 2]):
        active = {a: (data[k].G, data[k].v_rows) for k, a in enumerate(placement)}
        v_sp, i_sp = spice.simulate(hw, active)
        from reram_sim.supply import exact_linear
        g = np.zeros(4)
        for k, a in enumerate(placement):
            g[a] = data[k].i_load_nominal / hw.v_nom
        ex = exact_linear(hw.R, g, hw.v_nom)
        for k, a in enumerate(placement):
            assert v_sp[a] == pytest.approx(ex.v_local[a], rel=1e-9)
            assert np.allclose(i_sp[a], data[k].column_currents(ex.alpha[a]), rtol=1e-9)
