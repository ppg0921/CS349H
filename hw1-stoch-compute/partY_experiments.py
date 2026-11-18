# Part Y experiments: static analysis of 1/2*(w*x + b), then run it at the analyzer-selected length
import numpy as np

# load only the class/function definitions from stochastic.py (skip the script part at the bottom)
src = open("stochastic.py").read()
exec(src[:src.index('print("---- part a')])

# sanity check with the example in questions.md: (x + y) + z, precisions 0.01, 0.02, 0.03 -> 100
analysis = StochasticComputingStaticAnalysis()
analysis.stoch_add(analysis.stoch_add(analysis.stoch_var(0.01), analysis.stoch_var(0.02)), analysis.stoch_var(0.03))
print("example (x+y)+z size: %d" % analysis.get_size())

# same as PART_Y_test_analysis, but saves the histograms
np.random.seed(349)
precs = {"x": 0.1, "b": 0.1, "w": 0.01}
N_optimal = PART_Y_analyze_wxb_function(precs)
variables = {}
for i in range(10):
    variables["x"] = round(np.random.uniform(), 1)
    variables["w"] = round(np.random.uniform(), 2)
    variables["b"] = round(np.random.uniform(), 1)
    print(variables)
    run_stochastic_computation(lambda: PART_Y_execute_wxb_function(variables, N_optimal), ntrials=10000,
                               plot_name="partY_run%d" % i)
    print("")
