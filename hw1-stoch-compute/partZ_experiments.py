# Part Z experiments: 1/2*(x*x + x) with independent vs. reused bitstreams, and a delayed single-stream version
import numpy as np

# load only the class/function definitions from stochastic.py (skip the script part at the bottom)
src = open("stochastic.py").read()
exec(src[:src.index('print("---- part a')])
SC = PosStochasticComputing

ntrials = 10000
N = 1000

def execute_delayed_computation(value, N, k=1):
    # Q2: one (N+k)-bit stream; x and x delayed by k bits are uncorrelated
    reference_value = 1/2*(value*value + value)
    s = SC.to_stoch(value, N + k)
    x = s[:N]           # bits 0 .. N-1
    x_delayed = s[k:]   # bits k .. N+k-1
    tmp = SC.stoch_mul(x, x_delayed)
    result = SC.stoch_add(tmp, x)
    return reference_value, SC.from_stoch(result)

for v in [0.1, 0.3, 0.5, 0.7, 0.9]:
    print("==== x = %.1f, ref = 1/2*(x*x+x) = %f ====" % (v, 0.5 * (v * v + v)))
    print("-- save_rngs disabled (3 independent bitstreams)")
    run_stochastic_computation(lambda: PART_Z_execute_rng_efficient_computation(value=v, N=N, save_rngs=False),
                               ntrials, plot_name="partZ_x%.1f_independent" % v)
    print("-- save_rngs enabled (1 reused bitstream)")
    run_stochastic_computation(lambda: PART_Z_execute_rng_efficient_computation(value=v, N=N, save_rngs=True),
                               ntrials, plot_name="partZ_x%.1f_reused" % v)
    print("-- Q2: single (N+1)-bit bitstream, x AND (x delayed by 1 bit)")
    run_stochastic_computation(lambda: execute_delayed_computation(value=v, N=N, k=1),
                               ntrials, plot_name="partZ_x%.1f_delayed" % v)
    print()
