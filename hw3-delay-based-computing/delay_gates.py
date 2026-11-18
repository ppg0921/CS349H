import random
import math
import matplotlib.pyplot as plt
import matplotlib
from matplotlib import collections as matcoll
import numpy as np

PULSE = 1
NO_PULSE = 0
OUT_NAME = "out"


class Gate:
    ID = 0

    def __init__(self, name, ports, use_id=True):
        if use_id:
            self.id = name + str(Gate.fresh_id())
        else:
            self.id = name
        self.ports = ports

    def reset(self):
        raise Exception("overrideme: reset state of gate <%s>" % self.id)

    def execute(self, time, inputs):
        raise Exception("override me: process input pulse and returns if the gate produces a pulse or not")

    def delay(self):
        return 1e-10

    @classmethod
    def fresh_id(cls):
        ident = Gate.ID
        Gate.ID += 1
        return ident


class LastArrival(Gate):

    def __init__(self):
        Gate.__init__(self, "LA", ["A", "B"])

    def reset(self):
        self.seen_A = False
        self.seen_B = False
        self.fired = False

    def execute(self, time, inputs):
        in0, in1 = inputs["A"], inputs["B"]
        if in0 == PULSE:
            self.seen_A = True
        if in1 == PULSE:
            self.seen_B = True

        # fire once, when both pulses have arrived
        if self.seen_A and self.seen_B and not self.fired:
            self.fired = True
            return PULSE
        return NO_PULSE


class FirstArrival(Gate):

    def __init__(self):
        Gate.__init__(self, "FA", ["A", "B"])

    def reset(self):
        self.fired = False

    def execute(self, time, inputs):
        in0, in1 = inputs["A"], inputs["B"]
        # fire once, on the first pulse from either port
        if (in0 == PULSE or in1 == PULSE) and not self.fired:
            self.fired = True
            return PULSE
        return NO_PULSE


class Inhibition(Gate):

    def __init__(self):
        Gate.__init__(self, "INH", ["A", "B"])

    def reset(self):
        self.seen_A = False

    def execute(self, time, inputs):
        # A inhibits B: B passes through only if A has not arrived first
        inA, inB = inputs["A"], inputs["B"]
        if inA == PULSE and inB == PULSE and not self.seen_A:
            # simultaneous arrival: pass B with 50% probability
            self.seen_A = True
            return PULSE if random.random() < 0.5 else NO_PULSE

        if inA == PULSE:
            self.seen_A = True
        if inB == PULSE and not self.seen_A:
            return PULSE
        return NO_PULSE


class DigitalReadOutGate(Gate):

    def __init__(self):
        Gate.__init__(self, "DRO", ["A"])
        self.has_pulse = False

    def reset(self):
        self.has_pulse = False

    def delay(self):
        return 1e-10

    def execute(self, time, inputs):
        inp = inputs["A"]
        # remember that a pulse was seen, and pass it through
        if inp == PULSE:
            self.has_pulse = True
            return PULSE
        return NO_PULSE


class DelayGate(Gate):

    def __init__(self, delay_ns):
        Gate.__init__(self, "DEL", ["A"])
        self.delay_ns = delay_ns
        pass

    def reset(self):
        self.fire_time = math.inf
        self.fired = False

    def delay(self):
        return 1e-10

    def execute(self, time, inputs):
        inp = inputs["A"]
        # hold the pulse for delay_ns (in seconds) after it arrives
        if inp == PULSE and self.fire_time == math.inf:
            self.fire_time = time + self.delay_ns

        if time >= self.fire_time and not self.fired:
            self.fired = True
            return PULSE
        return NO_PULSE


class Input(Gate):

    def __init__(self, name):
        Gate.__init__(self, "IN.%s" % name, [], use_id=False)
        self.name = name

    def set_no_pulse(self):
        self.no_pulse = True
        self.pulse_window = (None, None)

    def set_pulse_window(self, tmin, tmax):
        self.pulse_window = (tmin, tmax)
        self.no_pulse = False

    def reset(self):
        self.generated_pulse = False
        if not self.no_pulse:
            tmin, tmax = self.pulse_window
            self.pulse_time = np.random.uniform(tmin, tmax)

    def execute(self, time, inputs):
        if self.generated_pulse or self.no_pulse:
            return NO_PULSE

        if time >= self.pulse_time:
            self.generated_pulse = True
            return PULSE

        return NO_PULSE
