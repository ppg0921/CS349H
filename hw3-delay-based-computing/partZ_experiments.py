import os
from delay_circuit import *

OUT_DIR = "partZ_results"
THRESHOLD = 5


def max_below_threshold_circuit():
    # computes max(X,Y) if max(X,Y) < 5, else no pulse
    circ = DelayBasedCircuit()
    inx = circ.add_gate(Input("X"))
    iny = circ.add_gate(Input("Y"))
    inc = circ.add_gate(Input("C"))
    la = circ.add_gate(LastArrival())
    # zero-length delay balances the constant path against the LastArrival path
    bal = circ.add_gate(DelayGate(0))
    inh = circ.add_gate(Inhibition())

    circ.add_wire(inx, la, "A")
    circ.add_wire(iny, la, "B")
    circ.add_wire(inc, bal, "A")
    # constant inhibits max(X,Y): max(X,Y) passes only if it arrives before C
    circ.add_wire(bal, inh, "A")
    circ.add_wire(la, inh, "B")
    return circ, inh


def max_above_threshold_circuit():
    # computes max(X,Y) if max(X,Y) > 5, else no pulse
    circ = DelayBasedCircuit()
    inx = circ.add_gate(Input("X"))
    iny = circ.add_gate(Input("Y"))
    inc = circ.add_gate(Input("C"))
    # each gate has a single output wire, so max(X,Y) is rebuilt from fresh inputs
    inx2 = circ.add_gate(Input("X2"))
    iny2 = circ.add_gate(Input("Y2"))
    la1 = circ.add_gate(LastArrival())
    la2 = circ.add_gate(LastArrival())
    bal_c = circ.add_gate(DelayGate(0))
    bal_max = circ.add_gate(DelayGate(0))
    inh = circ.add_gate(Inhibition())
    la_out = circ.add_gate(LastArrival())

    circ.add_wire(inx, la1, "A")
    circ.add_wire(iny, la1, "B")
    circ.add_wire(inc, bal_c, "A")
    # max(X,Y) inhibits C: C passes only if max(X,Y) > 5
    circ.add_wire(la1, inh, "A")
    circ.add_wire(bal_c, inh, "B")

    circ.add_wire(inx2, la2, "A")
    circ.add_wire(iny2, la2, "B")
    circ.add_wire(la2, bal_max, "A")
    # the passed C pulse enables max(X,Y): max(5, max(X,Y)) = max(X,Y)
    circ.add_wire(inh, la_out, "A")
    circ.add_wire(bal_max, la_out, "B")
    return circ, la_out


def expected_below(x, y):
    return max(x, y) if max(x, y) < THRESHOLD else None


def expected_above(x, y):
    return max(x, y) if max(x, y) > THRESHOLD else None


def observed(circ, out_gate, timing, traces):
    for (gate, port), value, *_ in circ.get_outputs(timing, traces):
        if gate == out_gate.id and port == OUT_NAME:
            return value
    return None


def run_tests(name, circ, out_gate, expected, tests):
    circ.render_circuit(os.path.join(OUT_DIR, "%s_circ" % name))
    print("== %s" % name)
    print("%3s %3s %10s %10s" % ("X", "Y", "expected", "observed"))
    for x, y in tests:
        values = {"X": x, "Y": y, "X2": x, "Y2": y, "C": THRESHOLD}
        # only pass values for inputs that exist in this circuit
        timing, traces = circ.simulate({k: v for k, v in values.items() if k in circ.inputs})
        circ.render(os.path.join(OUT_DIR, "%s_X%d_Y%d.png" % (name, x, y)), timing, traces)
        exp, obs = expected(x, y), observed(circ, out_gate, timing, traces)
        status = "ok" if exp == obs else "MISMATCH"
        print("%3d %3d %10s %10s  %s" % (x, y, exp, obs, status))


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    tests = [(2, 3), (4, 1), (0, 4), (7, 2), (3, 8), (6, 9)]

    circ, out_gate = max_below_threshold_circuit()
    run_tests("partZ", circ, out_gate, expected_below, tests)

    circ, out_gate = max_above_threshold_circuit()
    run_tests("partZ2", circ, out_gate, expected_above, tests)
