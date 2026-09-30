import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import math
import os
import sys

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

class PosStochasticComputing:
    APPLY_FLIPS = False
    APPLY_SHIFTS = False
    # per-bit error probabilities
    FLIP_PROB = 0.0001
    SHIFT_PROB = 0.0001

    @classmethod
    def apply_bitshift(cls, bitstream):
        if not PosStochasticComputing.APPLY_SHIFTS:
            return bitstream

        # a random draw per index decides where shift errors occur (at most one shift per index)
        n = len(bitstream)
        error = np.random.uniform(size=n) < PosStochasticComputing.SHIFT_PROB
        # duplicate the bit at each error index, then drop the tail to keep the length
        repeats = np.where(error, 2, 1)
        return np.repeat(bitstream, repeats)[:n]

    @classmethod
    def apply_bitflip(self, bitstream):
        if not PosStochasticComputing.APPLY_FLIPS:
            return bitstream

        # a random draw per index decides where flip errors occur; flip those bits only
        error = np.random.uniform(size=len(bitstream)) < PosStochasticComputing.FLIP_PROB
        return np.bitwise_xor(bitstream, error.astype(np.uint8))



    @classmethod
    def to_stoch(cls, prob, nbits):
        assert(prob <= 1.0 and prob >= 0.0)
        # each bit is 1 if a uniform random draw in [0,1) falls below prob
        bitstream = (np.random.uniform(size=nbits) < prob).astype(np.uint8)
        # storage error on the generated bitstream
        return cls.apply_bitflip(bitstream)

    @classmethod
    def stoch_add(cls, bitstream, bitstream2):
        assert(len(bitstream) == len(bitstream2))
        # timing error: the second input lags behind the first
        bitstream2 = cls.apply_bitshift(bitstream2)
        # scaled addition (MUX): select bit from bitstream with prob 0.5, else from bitstream2
        select = np.random.uniform(size=len(bitstream)) < 0.5
        result = np.where(select, bitstream, bitstream2).astype(np.uint8)
        # computation error on the result
        return cls.apply_bitflip(result)

    @classmethod
    def stoch_mul(cls, bitstream, bitstream2):
        assert(len(bitstream) == len(bitstream2))
        # timing error: the second input lags behind the first
        bitstream2 = cls.apply_bitshift(bitstream2)
        # multiplication (AND gate)
        result = np.bitwise_and(bitstream, bitstream2)
        # computation error on the result
        return cls.apply_bitflip(result)

    @classmethod
    def from_stoch(cls, result):
        # value = (# of 1s) / (bitstream length)
        return np.sum(result) / len(result)

class StochasticComputingStaticAnalysis:

    def __init__(self):
        # smallest bitstream length that satisfies every value seen so far
        self.size = 1

    def req_length(self, smallest_value):
        # a length N is sufficient if N * smallest_value >= 1
        # (subtract a small epsilon so float error, e.g. 1/0.0010000000000000002, doesn't round up)
        return int(math.ceil(1.0 / smallest_value - 1e-9))

    def update_size(self, prec):
        self.size = max(self.size, self.req_length(prec))

    def stoch_var(self, prec):
        result_prec = prec
        self.update_size(result_prec)
        return result_prec


    def stoch_add(self, prec1, prec2):
        # scaled addition 1/2*(a+b): smallest result is 1/2*(prec1+prec2) >= min(prec1, prec2)
        result_prec = 0.5 * (prec1 + prec2)
        self.update_size(result_prec)
        return result_prec


    def stoch_mul(self, prec1, prec2):
        # multiplication a*b: smallest result is prec1*prec2
        result_prec = prec1 * prec2
        self.update_size(result_prec)
        return result_prec

    def get_size(self):
        return self.size



# run a stochastic computation for ntrials trials
def run_stochastic_computation(lambd, ntrials, visualize=True, summary=True, plot_name=None):
    results = []
    reference_value, _ = lambd()
    for i in range(ntrials):
        _,result = lambd()
        results.append(result)

    if visualize:
        nbins = math.floor(np.sqrt(ntrials))
        plt.hist(results,bins=nbins)
        plt.axvline(x=reference_value, color="red")
        if plot_name is not None:
            plt.savefig(os.path.join(RESULTS_DIR, plot_name + ".png"))
        plt.close()
    if summary:
        print("ref=%f" % (reference_value))
        print("mean=%f" % np.mean(results))
        print("std=%f" % np.std(results))




def PART_A_example_computation(bitstream_len):
    # expression: 1/2*(0.8 * 0.4 + 0.6)
    reference_value = 1/2*(0.8 * 0.4 + 0.6)
    w = PosStochasticComputing.to_stoch(0.8, bitstream_len)
    x = PosStochasticComputing.to_stoch(0.4, bitstream_len)
    y = PosStochasticComputing.to_stoch(0.6, bitstream_len)
    tmp = PosStochasticComputing.stoch_mul(x, w)
    result = PosStochasticComputing.stoch_add(tmp, y)
    return reference_value, PosStochasticComputing.from_stoch(result)


def PART_Y_analyze_wxb_function(precs):
    # 1/2*(w*x + b)
    analysis = StochasticComputingStaticAnalysis()
    w_prec = analysis.stoch_var(precs["w"])
    x_prec = analysis.stoch_var(precs["x"])
    b_prec = analysis.stoch_var(precs["b"])
    res_prec = analysis.stoch_mul(w_prec, x_prec)
    analysis.stoch_add(res_prec, b_prec)
    N = analysis.get_size()
    print("best size: %d" % N)
    return N

def PART_Y_execute_wxb_function(values, N):
    # expression: 1/2*(w*x + b)
    w = values["w"]
    x = values["x"]
    b = values["b"]
    reference_value = 1/2*(w*x + b)
    w = PosStochasticComputing.to_stoch(w, N)
    x = PosStochasticComputing.to_stoch(x, N)
    b = PosStochasticComputing.to_stoch(b, N)
    tmp = PosStochasticComputing.stoch_mul(x, w)
    result = PosStochasticComputing.stoch_add(tmp, b)
    return reference_value, PosStochasticComputing.from_stoch(result)


def PART_Y_test_analysis():
    precs = {"x": 0.1, "b":0.1, "w":0.01}
    # apply the static analysis to the w*x+b expression, where the precision of x and b is 0.1 and
    # the precision of w is 0.01
    N_optimal = PART_Y_analyze_wxb_function(precs)
    print("best size: %d" % N_optimal)

    variables = {}
    for _ in range(10):
        variables["x"] = round(np.random.uniform(),1)
        variables["w"] = round(np.random.uniform(),2)
        variables["b"] = round(np.random.uniform(),1)
        print(variables)
        run_stochastic_computation(lambda : PART_Y_execute_wxb_function(variables,N_optimal), ntrials=10000, visualize=True)
        print("")


def PART_Z_execute_rng_efficient_computation(value,N,save_rngs=True):
    # expression: 1/2*(x*x+x)
    xv = value
    reference_value = 1/2*(xv*xv + xv)
    if save_rngs:
        x = PosStochasticComputing.to_stoch(xv, N)
        x2 = x
        x3 = x
    else:
        x = PosStochasticComputing.to_stoch(xv, N)
        x2 = PosStochasticComputing.to_stoch(xv, N)
        x3 = PosStochasticComputing.to_stoch(xv, N)

    tmp = PosStochasticComputing.stoch_mul(x, x2)
    result = PosStochasticComputing.stoch_add(tmp,x3)
    return reference_value, PosStochasticComputing.from_stoch(result)



print("---- part a: effect of length on stochastic computation ---")
ntrials = 10000
run_stochastic_computation(lambda : PART_A_example_computation(bitstream_len=10), ntrials)
run_stochastic_computation(lambda : PART_A_example_computation(bitstream_len=100), ntrials)
run_stochastic_computation(lambda : PART_A_example_computation(bitstream_len=1000), ntrials)


# Part X, introduce non-idealities
PosStochasticComputing.APPLY_FLIPS = True
PosStochasticComputing.APPLY_SHIFTS =False
print("---- part x: effect of bit flips ---")
run_stochastic_computation(lambda : PART_A_example_computation(bitstream_len=1000), ntrials)
PosStochasticComputing.APPLY_FLIPS = False
PosStochasticComputing.APPLY_SHIFTS = True
print("---- part x: effect of bit shifts ---")
run_stochastic_computation(lambda : PART_A_example_computation(bitstream_len=1000), ntrials)
PosStochasticComputing.APPLY_FLIPS = False
PosStochasticComputing.APPLY_SHIFTS =False


# Part Y, apply static analysis
print("---- part y: apply static analysis ---")
PART_Y_test_analysis()

# Part Z, resource efficent rng generation
print("---- part z: one-rng optimization ---")
for _ in range(5):
    v = round(np.random.uniform(),1)
    print(f"x = {v}")
    print("running with save_rngs disabled")
    run_stochastic_computation(lambda : PART_Z_execute_rng_efficient_computation(value=v, N=1000, save_rngs=False), ntrials)
    print("running with save_rngs enabled")
    run_stochastic_computation(lambda : PART_Z_execute_rng_efficient_computation(value=v, N=1000, save_rngs=True), ntrials)