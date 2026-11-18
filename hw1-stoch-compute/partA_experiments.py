# Extra experiments for Part A Q2 and Q4
import sys
sys.argv = [sys.argv[0], "NONE"]   # import stochastic.py without running any part
import numpy as np
from stochastic import PosStochasticComputing as SC, run_stochastic_computation

ntrials = 10000
N = 1000

print("---- Q2: smallest representable value in a %d-bit stream = 1/%d = %f ----" % (N, N, 1/N))
vals = np.array([SC.from_stoch(SC.to_stoch(1/N, N)) for _ in range(ntrials)])
print("mean=%f std=%f" % (vals.mean(), vals.std()))
for k in range(5):
    print("P(stream has %d ones -> value %.3f) = %.4f" % (k, k/N, np.mean(vals == k/N)))
print("P(value exactly 0.001) = %.4f   (theory: 1000*0.001*0.999^999 = %.4f)" % (np.mean(vals == 1/N), 1000*0.001*0.999**999))
print("P(value == 0)          = %.4f   (theory: 0.999^1000 = %.4f)" % (np.mean(vals == 0), 0.999**1000))

print()
print("---- Q4: 0.1*0.1*0.1*0.1 = 1e-4 with N=%d, each constant a unique bitstream ----" % N)
def q4_computation(bitstream_len=N):
    ref = 0.1*0.1*0.1*0.1
    a = SC.to_stoch(0.1, bitstream_len)
    b = SC.to_stoch(0.1, bitstream_len)
    c = SC.to_stoch(0.1, bitstream_len)
    d = SC.to_stoch(0.1, bitstream_len)
    res = SC.stoch_mul(SC.stoch_mul(a, b), SC.stoch_mul(c, d))
    return ref, SC.from_stoch(res)
run_stochastic_computation(q4_computation, ntrials, plot_name="partA_q4")
vals = np.array([q4_computation()[1] for _ in range(ntrials)])
print("fraction of trials that return exactly 0: %.4f   (theory: (1-1e-4)^1000 = %.4f)" % (np.mean(vals == 0), (1-1e-4)**1000))
print("possible outputs are only multiples of 1/%d; observed values: %s" % (N, sorted(set(vals.round(4)))))
