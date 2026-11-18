"""Option 2 go/no-go: accuracy floor without any supply drop, bit-serial inputs.

For each encoding (differential, offset_digital, offset_unit) the loss vs.
A_SW is measured with alpha = 1 for:
  adc_only    ideal arrays (8-bit ADC per block only)
  prog_error  CrossSim RRAMWan programming error, no wire resistance
  wire_R      1 ohm per cell segment, no programming error
  both        programming error + wire resistance (the chip used later)
Variants with wire resistance are run with the integer weights programmed
as-is and with IR-drop pre-distortion (backends.predistort; cells that would
need more than G_max are clipped). Programming-error variants use chip seeds
0, 1, 2. 'both' is also measured with 64 and 32 rows per read (chip seed 0).

Headroom: per encoding, the top of the weight mapping as a fraction s of the
device range (physics.py "Headroom"; chosen in scripts/option2_headroom.py).
s = 1 is plain clipping.

GO if offset_digital 'both' with pre-distortion (rows 128) has a mean
search-set loss over the three chips <= 3 pp.

Usage: python scripts/option2_floor.py [enc=s ...] [--out NAME]
  e.g. offset_digital=0.9 offset_unit=0.9 --out floor_headroom
Writes results/option2/<NAME>.json (default floor.json).
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict, replace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from reram_sim.backends import predistort  # noqa: E402
from reram_sim.evaluator import build_chip, evaluate  # noqa: E402
from reram_sim.hardware import branched_chain  # noqa: E402
from reram_sim.physics import ArrayPhysics  # noqa: E402
from reram_sim.qmlp import QuantMLP, accuracy, load_data  # noqa: E402
from reram_sim.workload import partition_mlp, sequential_schedule  # noqa: E402

OUT = os.path.join(ROOT, "results", "option2")
ENCODINGS = ["differential", "offset_digital", "offset_unit"]
GO_LIMIT_PP = 3.0
VARIANTS = {  # name -> (programming_error, wire R, backend)
    "adc_only": (None, 0.0, "ideal"),
    "prog_error": ("RRAMWan", 0.0, "crosssim"),
    "wire_R": (None, 1.0, "crosssim"),
    "both": ("RRAMWan", 1.0, "crosssim"),
}


def workload(phys: ArrayPhysics, dims, rows_per_read=None):
    return partition_mlp(dims, phys.rows, phys.cols, phys.cols_per_output, phys.extra_cols,
                         phys.input_bits, rows_per_read)


def physics(enc, s=1.0, **kw):
    base = ArrayPhysics(encoding=enc, **kw)
    return base if s == 1.0 else replace(base, g_top=base.g_min + s * (base.g_max - base.g_min))


def main(headroom_s: dict, out_name: str):
    os.makedirs(OUT, exist_ok=True)
    qm, d = QuantMLP.load(), load_data()
    xs, xt = qm.quantize_input(d["x_search"]), qm.quantize_input(d["x_test"])
    sw = {"search": accuracy(qm.forward_codes(xs), d["y_search"]),
          "test": accuracy(qm.forward_codes(xt), d["y_test"])}
    rows, t0 = [], time.time()

    def run(enc, variant, seed, rows_per_read=None, pre=False):
        perr, rp, backend = VARIANTS[variant]
        phys = physics(enc, headroom_s[enc], programming_error=perr, rp_row=rp, rp_col=rp)
        wl = workload(phys, qm.dims, rows_per_read)
        hw = branched_chain(4, 4, 0.0, 0.0, 0.0, phys.rows, phys.physical_cols, phys.v_read)
        p = {b.id: b.id for b in wl.blocks}
        chip = build_chip(qm, wl, phys, d["x_calib"], chip_seed=seed, backend=backend, predistort_ir=pre)
        s = sequential_schedule(wl)
        loss = {k: sw[k] - evaluate(chip, hw, p, s, x, alpha_mode="none", record_errors=False).accuracy(y)
                for k, x, y in [("search", xs, d["y_search"]), ("test", xt, d["y_test"])]}
        rows.append({"encoding": enc, "variant": variant, "chip_seed": seed, "predistort": pre,
                     "rows_per_read": rows_per_read or phys.rows,
                     "loss_search_pp": loss["search"], "loss_test_pp": loss["test"]})
        print(f"{enc:15s} {variant:10s} {'predist' if pre else 'as-is  '} seed {seed} rows {rows_per_read or 128:3d}: "
              f"search {loss['search']:5.2f}  test {loss['test']:5.2f}   ({time.time() - t0:.0f}s)", flush=True)

    pre_summary = {}
    for enc in ENCODINGS:
        run(enc, "adc_only", 0)
        for seed in (0, 1, 2):
            run(enc, "prog_error", seed)
        for pre in (False, True):
            run(enc, "wire_R", 0, pre=pre)
            for seed in (0, 1, 2):
                run(enc, "both", seed, pre=pre)
        for rpr in (64, 32):
            run(enc, "both", 0, rpr, pre=True)
        phys = physics(enc, headroom_s[enc])
        infos = [predistort(phys, qm.W_int[b.layer][b.out_range[0]:b.out_range[1], b.in_range[0]:b.in_range[1]])[1]
                 for b in workload(phys, qm.dims).blocks]
        n = sum(i.n_cells for i in infos)
        pre_summary[enc] = {
            "blocks": [asdict(i) for i in infos],
            "clipped_frac": sum(i.n_clipped for i in infos) / n,
            "mean_abs_err_before": sum(i.mean_abs_err_before * i.n_cells for i in infos) / n,
            "mean_abs_err_after": sum(i.mean_abs_err * i.n_cells for i in infos) / n,
            "max_iterations": max(i.iterations for i in infos),
            "all_converged": all(i.converged for i in infos),
        }
        s = pre_summary[enc]
        print(f"   pre-distortion {enc}: clipped {100 * s['clipped_frac']:.1f}% of cells, mean |error| "
              f"{s['mean_abs_err_before']:.3f} -> {s['mean_abs_err_after']:.3f} weight units, "
              f"<= {s['max_iterations']} iterations, converged {s['all_converged']}", flush=True)

    def mean_both(enc, pre):
        return float(np.mean([r["loss_search_pp"] for r in rows if r["encoding"] == enc and r["variant"] == "both"
                              and r["rows_per_read"] == 128 and r["predistort"] == pre]))

    summary = {enc: {"as_is": mean_both(enc, False), "predistort": mean_both(enc, True)} for enc in ENCODINGS}
    go = summary["offset_digital"]["predistort"] <= GO_LIMIT_PP
    with open(os.path.join(OUT, f"{out_name}.json"), "w") as f:
        json.dump({"A_SW": sw, "headroom_s": headroom_s, "rows": rows, "mean_both_search_pp": summary,
                   "predistortion": pre_summary, "go_limit_pp": GO_LIMIT_PP, "go": go}, f, indent=1)
    print("\nmean 'both' search loss (3 chips):",
          {k: {m: round(v, 2) for m, v in x.items()} for k, x in summary.items()})
    print("GO" if go else "NO-GO", f"(limit {GO_LIMIT_PP} pp for offset_digital with pre-distortion, headroom s={headroom_s})")


if __name__ == "__main__":
    args, out = sys.argv[1:], "floor"
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        args = args[:i] + args[i + 2:]
    hs = {enc: 1.0 for enc in ENCODINGS}
    for a in args:
        k, v = a.split("=")
        if k not in hs:
            raise SystemExit(f"unknown encoding {k!r}")
        hs[k] = float(v)
    main(hs, out)
