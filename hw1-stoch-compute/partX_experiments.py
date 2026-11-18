# Part X experiments: bit-flip / bit-shift errors on 1/2*(0.8*0.4 + 0.6)
import numpy as np

# load only the class/function definitions from stochastic.py (skip the script part at the bottom)
src = open("stochastic.py").read()
exec(src[:src.index('print("---- part a')])
SC = PosStochasticComputing

ntrials = 10000

def flip_expected(e):
    # analytic mean with flips on every generated stream and every op output: p -> p + e(1-2p)
    f = lambda p: p + e * (1 - 2 * p)
    w, x, y = f(0.8), f(0.4), f(0.6)
    tmp = f(w * x)
    return f(0.5 * (tmp + y))

for kind in ["flip", "shift"]:
    for p in [0.0001, 0.1]:
        SC.APPLY_FLIPS = (kind == "flip")
        SC.APPLY_SHIFTS = (kind == "shift")
        SC.FLIP_PROB = p
        SC.SHIFT_PROB = p
        print("==== bit-%s error, per-bit probability %g ====" % (kind, p))
        if kind == "flip":
            print("analytic expected mean with flips = %f" % flip_expected(p))
        for L in [10, 100, 1000, 10000]:
            print("-- bitstream_len=%d" % L)
            run_stochastic_computation(lambda: PART_A_example_computation(bitstream_len=L), ntrials,
                                       plot_name="partX_%s_p%g_len%d" % (kind, p, L))
        print()

# restore ideal behavior
SC.APPLY_FLIPS = False
SC.APPLY_SHIFTS = False
SC.FLIP_PROB = 0.0001
SC.SHIFT_PROB = 0.0001
