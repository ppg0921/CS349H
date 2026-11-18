"""Plan Steps 3.1-3.2: fixture read comparison and first-order vs. SPICE sweep.

Outputs (results/step3/):
  fixture_cases.csv  rail voltage, pre-ADC current, ADC codes for the three
                     fixture schedules under first-order, exact, and ngspice
  spice_sweep.csv    change at array A caused by array B, first-order vs SPICE,
                     over B's input, B active/idle, supply-resistance scale,
                     load scale, and same/different branch
"""

from __future__ import annotations

import csv
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reram_sim import spice  # noqa: E402
from reram_sim.adc import ADC  # noqa: E402
from reram_sim.supply import first_order, exact_linear  # noqa: E402
from reram_sim.toy import (  # noqa: E402
    FIXTURE_ADC, FIXTURE_CURRENT_ERROR_LIMIT, ToyBlock, fixture_cases, fixture_data,
    fixture_feasible, fixture_hardware, fixture_workload, run_toy,
)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "step3")


def fixture_table():
    hw, wl, data = fixture_hardware(), fixture_workload(), fixture_data()
    rows = []
    for name, (p, s) in fixture_cases().items():
        res = {m: run_toy(hw, wl, p, s, data, FIXTURE_ADC, m) for m in ("first_order", "exact")}
        # ngspice: simulate each slot's active set
        sp = {}
        for slot in s.slots:
            active = {p[wl.reads[r].block]: (data[wl.reads[r].block].G, data[wl.reads[r].block].v_rows)
                      for r in slot}
            v, i = spice.simulate(hw, active)
            for a in active:
                sp[a] = (v[a], i[a])
        for k, r in enumerate(res["first_order"]):
            ex = res["exact"][k]
            v_sp, i_sp = sp[r.array]
            rows.append({
                "case": name, "read": r.read, "array": r.array, "slot": r.slot,
                "v_local_first_order_V": r.v_local, "v_local_exact_V": ex.v_local,
                "v_local_spice_V": v_sp,
                "drop_first_order_mV": 1e3 * (hw.v_nom - r.v_local),
                "drop_spice_mV": 1e3 * (hw.v_nom - v_sp),
                "i_col_first_order_uA": 1e6 * r.i_cols[0], "i_col_spice_uA": 1e6 * i_sp[0],
                "current_error_pct": 100 * r.rel_current_error,
                "adc_code_first_order": int(r.codes[0]), "adc_code_exact": int(ex.codes[0]),
                "adc_code_spice": int(FIXTURE_ADC.codes(i_sp[0])),
                "adc_code_nominal": int(r.codes_nominal[0]),
                "within_0.8pct_limit": fixture_feasible(res["first_order"], FIXTURE_CURRENT_ERROR_LIMIT),
            })
    return rows


def spice_sweep():
    """A = array 0, input fixed at full scale. B = array 1 (same branch) or 2."""
    base_hw = fixture_hardware()
    base = fixture_data()[0]
    rows = []
    r_scales = [0.1, 0.3, 1, 3, 10, 30, 100]
    load_scales = [1, 3, 10, 30]
    u_bs = [0.25, 0.5, 0.75, 1.0]
    for r_scale, load_scale, b_arr in itertools.product(r_scales, load_scales, [1, 2]):
        hw = base_hw.with_supply_scale(r_scale)
        A = ToyBlock(base.G * load_scale, base.v_rows.copy())
        # one fixed ADC per load setting, shared by every model and B setting
        adc = ADC(bits=10, full_scale=1.28 * A.column_currents()[0], signed=False)
        # A alone
        v_alone_sp, i_alone_sp = spice.simulate(hw, {0: (A.G, A.v_rows)})
        i_nom = np.zeros(4)
        i_nom[0] = A.i_load_nominal
        fo_alone = first_order(hw.R, i_nom, hw.v_nom)
        for u_b in u_bs:
            B = ToyBlock(base.G * load_scale, base.v_rows * u_b)
            v_sp, i_sp = spice.simulate(hw, {0: (A.G, A.v_rows), b_arr: (B.G, B.v_rows)})
            i_nom2 = i_nom.copy()
            i_nom2[b_arr] = B.i_load_nominal
            fo = first_order(hw.R, i_nom2, hw.v_nom)
            ex = exact_linear(hw.R, i_nom2 / hw.v_nom, hw.v_nom)
            dv_fo = fo_alone.v_local[0] - fo.v_local[0]  # change at A caused by B
            dv_sp = v_alone_sp[0] - v_sp[0]
            i_fo = A.column_currents(fo.alpha[0])[0]
            i_fo_alone = A.column_currents(fo_alone.alpha[0])[0]
            rows.append({
                "r_scale": r_scale, "load_scale": load_scale,
                "B_branch": "same" if b_arr == 1 else "different", "u_B": u_b,
                "R_self_ohm": hw.R[0, 0], "R_AB_ohm": hw.R[0, b_arr],
                "i_load_A_nominal_mA": 1e3 * A.i_load_nominal,
                "drop_A_alone_spice_pct": 100 * (hw.v_nom - v_alone_sp[0]) / hw.v_nom,
                "drop_A_with_B_spice_pct": 100 * (hw.v_nom - v_sp[0]) / hw.v_nom,
                "drop_A_with_B_first_order_pct": 100 * (hw.v_nom - fo.v_local[0]) / hw.v_nom,
                "exact_minus_spice_V": ex.v_local[0] - v_sp[0],
                "change_at_A_spice_mV": 1e3 * dv_sp,
                "change_at_A_first_order_mV": 1e3 * dv_fo,
                "change_rel_error_pct": 100 * (dv_fo - dv_sp) / dv_sp,
                "total_drop_rel_error_pct":
                    100 * ((hw.v_nom - fo.v_local[0]) - (hw.v_nom - v_sp[0])) / (hw.v_nom - v_sp[0]),
                "code_A_alone_spice": int(adc.codes(i_alone_sp[0][0])),
                "code_A_alone_first_order": int(adc.codes(i_fo_alone)),
                "code_A_with_B_spice": int(adc.codes(i_sp[0][0])),
                "code_A_with_B_first_order": int(adc.codes(i_fo)),
                "first_order_flag": "invalid" if fo.invalid[0] else ("warn" if fo.warn[0] else "ok"),
            })
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.9g}" if isinstance(v, float) else v) for k, v in r.items()})


def main():
    os.makedirs(OUT, exist_ok=True)
    fx = fixture_table()
    write_csv(os.path.join(OUT, "fixture_cases.csv"), fx)
    print("Fixture (one row per read; both columns of a read are identical):")
    print(f"{'case':26s} {'arr':>3s} {'drop fo/spice mV':>18s} {'I_col uA':>9s} "
          f"{'err %':>6s} {'code fo/ex/sp':>14s} {'<=0.8%':>6s}")
    for r in fx:
        print(f"{r['case']:26s} {r['array']:3d} {r['drop_first_order_mV']:8.4f}/{r['drop_spice_mV']:8.4f} "
              f"{r['i_col_first_order_uA']:9.4f} {r['current_error_pct']:6.3f} "
              f"{r['adc_code_first_order']:4d}/{r['adc_code_exact']:4d}/{r['adc_code_spice']:4d} "
              f"{str(r['within_0.8pct_limit']):>6s}")
    sw = spice_sweep()
    write_csv(os.path.join(OUT, "spice_sweep.csv"), sw)
    print(f"\nSPICE sweep: {len(sw)} points -> {OUT}/spice_sweep.csv")
    print("max |exact - spice| rail voltage:", max(abs(r["exact_minus_spice_V"]) for r in sw))
    print(f"\n{'A drop alone (SPICE)':>22s} {'B':>9s} {'change@A rel err':>17s} "
          f"{'codes differ (with B)':>22s}")
    for r_scale, load_scale in itertools.product([0.1, 1, 10, 100], [1, 10, 30]):
        sel = [r for r in sw if r["r_scale"] == r_scale and r["load_scale"] == load_scale]
        for br in ("same", "different"):
            s2 = [r for r in sel if r["B_branch"] == br]
            err = max(abs(r["change_rel_error_pct"]) for r in s2)
            ndiff = sum(r["code_A_with_B_spice"] != r["code_A_with_B_first_order"] for r in s2)
            print(f"{s2[0]['drop_A_alone_spice_pct']:21.3f}% {br:>9s} {err:16.2f}% "
                  f"{ndiff:>10d}/{len(s2)} (R x{r_scale}, load x{load_scale})")


if __name__ == "__main__":
    main()
