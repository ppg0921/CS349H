# Answers: Delay-Based Computing
## AI Disclosure
For each problem, I tell AI how to implement (ex: what each gate does and how to implement the circuit). Then I ask AI to implement the python for me. I also ask AI to find the constant in Z.3 and run experiments in Z.1 and W.5. AI also insert the images in answer.md. I also ask AI to check my answer for me. AI also help me type down the title of each problem in answers.md.

## Part X: Understanding Delay-Based Encodings [8 points]

### X.1
**Q:** What does each numbered segment in the input image represent? What does it mean when a pulse (vertical line) is contained within a numbered segment?

**A:**
The numbered segment represents time segment. The number indicates the value that the pulse represent if the pulse is contained within the numbered segment.

### X.2
**Q:** What kind of value does an earlier pulse encode, what kind of value does a later pulse encode?

**A:**
Earlier pulse encodes smaller value than a later pulse.

### X.3
**Q:** Run the simulation multiple times. Do you observe any variations in the plots from execution to execution?

**A:**
Yes, different executions produce pulses at different locations within the same time segment.

### X.4
**Q:** Look at the pulse summary printed to console. How is a gate's numerical values computed from the relative delay and segment time? How is the relative delay computed from the absolute delay and the gate's settling time?

**A:**
numerical value = floor(relative delay / segment time)
relative delay = absolute delay - settling time


---

## Part Y: Implementing the Delay Gates [8 pts]

### Y.1 First Arrival (`FirstArrival`)
**Q:** Describe any internal state maintained by the gate, and what the reset operation and execution functions do for this gate.

**A:**
- Internal state: fire. It documents whether the gate has fired.
- `reset`: set fire signal to false.
- `execute`: detects pulses. If two pulses fire at the same time, or if a pulse arrives and the gate has not yet fired, then output a PULSE signal.

### Y.2 Last Arrival (`LastArrival`)
**Q:** Describe any internal state maintained by the gate, and what the reset operation and execution functions do for this gate.

**A:**
- Internal state: seen_A, seen_B, fired.
    - seen_A: pulse for input A has arrived.
    - seen_B: pulse for input B has arrived.
    - fired: the gate has fired
- `reset`: set seen_A, seen_B, fired to false
- `execute`: set seen_A, seen_B if pulse for input A, B has arrived, respectively. If both has arrived and not yet fired, send a output PULSE.

### Y.3 Delay (`Delay`)
**Q:** Describe any internal state maintained by the gate, and what the reset operation and execution functions do for this gate. What does the circuit described in the `test_delay_gate` function do to the input value?

**A:**
- Internal state: fire_time and fired.
    - fire_time: the time that output PULSE should be sent
    - fired: the gate has fired
- `reset`: set fire_time to infinite so that there will be no pulse by default. Also, the fired signal is set to False. 
- `execute`: when a input PULSE is detected, compute the fire_time by adding the current time with the delay time. Then, if current time is greater than or equal to the fire time and the gate has not fired yet, output a PULSE
- Effect of the `test_delay_gate` circuit on the input:
It delay the input by 2*segment_time and output a PULSE at that time.

### Y.4 Inhibition (`Inhibition`)
**Q:** Describe any internal state maintained by the gate, and what the reset operation and execution functions do for this gate. (Simultaneous pulses → emit with 50% probability.)

**A:**
- Internal state: seen_A. It documents whether PULSE for input A has arrived.
- `reset`: set seen_A as False
- `execute`: if PULSE of A and B arrives at the same time, then output PULSE with a 50% chance. Otherwise, it sets the seen_A value when A PULSE arrives, and output a PULSE if B PULSE arrives and seen_A is not set.

---

## Part Z: Using Delay-Based Computing [6 pts + 6 extra credit]

Target function:

```
if max(X,Y) < 5:
    return max(X,Y)
else:
    <no pulse>
```

### Z.1 [4 pts]
**Q:** What is the structure of the circuit you implemented? Include a diagram of the circuit in your writeup.

**A:**
We first implement max(X,Y) with late arrival gate with X, Y as input. We also prepare a constant input C=5 and pass it through a delay(0) gate to balance the delay. Then, 5 and max(X,Y) are sent into a inhibition gate to produce a output PULSE if max(X,Y)<5.
<img src="https://lh3.googleusercontent.com/d/1SdRcne-1hD4FvPf_KCT6FrC3ScR5Lp6O" width="600">



Test results (`partZ_experiments.py`):

| X | Y | Expected | Observed |
|---|---|----------|----------|
| 2 | 3 | 3 | 3 |
| 4 | 1 | 4 | 4 |
| 0 | 4 | 4 | 4 |
| 7 | 2 | no pulse | no pulse |
| 3 | 8 | no pulse | no pulse |
| 6 | 9 | no pulse | no pulse |

### Z.1extra [4 extra credit]
**Q:** What if the `<` operation is replaced with `>`? What is the structure of the circuit you implemented? Include a diagram of the circuit in your writeup.

**A:**
If simply swapping the two input to the inhibition gate, the max(X,Y) value will be suppressed. So we use INH(max(X,Y), 5) as a select signal (A PULSE will be produced if max(X,Y)>5). Then we send this select signal along with max(X,Y) to a late arrival gate. Since we already know max(X,Y)>5 if a select signal is produced, the final output will always be max(X,Y) if select PULSE exists.
<img src="https://lh3.googleusercontent.com/d/1zYjYe67gjoJrECKczu5x_0h9NmMI1fhw" width="600">

Test results (`partZ_experiments.py`):

| X | Y | Expected | Observed |
|---|---|----------|----------|
| 2 | 3 | no pulse | no pulse |
| 4 | 1 | no pulse | no pulse |
| 0 | 4 | no pulse | no pulse |
| 7 | 2 | 7 | 7 |
| 3 | 8 | 8 | 8 |
| 6 | 9 | 9 | 9 |

### Z.2 — Log domain: multiplication and scaling [2 pts]
**Q:** Describe how you can implement multiplication and constant value scaling in log domain.

**A:**
- Multiplication: Encode the value so that delay = -ln(value), and value = exp(-delay). Then we perform additon of the two value to get exp(-delay1 + (-delay2)), so the decoded value would be value1*value2.
- Constant scaling: encode the value and the constant using delay = -ln(value). Then pass the value over a delay gate with delay = -ln(constant). After getting the signal, we can then decode the output to get the multiplication result.

### Z.3 — Log domain: addition approximation [2 extra credit]
**Q:** Could you devise a similar approximation approach for addition (you may focus on `x'+y'=0`)? Write the expression using only `min`, `max`, `inhibit`. Include a figure showing how good the approximation is. When the desired constant > 1, we need to offset all values by K so that the delay is positive.

**A:**

Expression:

```
z' ≈ min( x', y', max(x'-C_1, y'-D_1), max(x'-D_1, y'-C_1), ..., max(x'-C_n, y'-D_n), max(x'-D_n, y'-C_n) )
```
Since delay gates cannot delay by a negative number, the circuit computes everything shifted by K = max(C_i, D_i):
```
z' + K ≈ min( x'+K, y'+K, max(x'+E_i, y'+F_i), max(x'+F_i, y'+E_i) ),  E_i = K - C_i >= 0,  F_i = K - D_i >= 0
```
I chose C_i, D_i numerically (differential evolution in `partZ_addition_approx.py`) to minimize the worst-case error over x' ∈ [0, 2]

<img src="https://lh3.googleusercontent.com/d/1xF6n9m99RPXUHVpgoWIVuERuq8TSyD2a" width="600">

---

## Part W: Digital Logic with Delay-Based Computing [14 pts]

### W.1 AND gate
**Q:** Implement the `and` gate using delay logic. How did you implement this gate?

**A:**
Assume the input is a and b, and their negation is a_b and b_b respectively. Then, we use late arrival gate to compute ab using a and b as input, and we use first arrival gate to compute bar(ab) using a_b and b_b as input.
### W.2 OR gate
**Q:** Implement the `or` gate using delay logic. How did you implement this gate?

**A:**
Assume the input is a and b, and their negation is a_b and b_b respectively. Then, we use first arrival gate to compute a+b using a and b as input, and we use late arrival gate to compute bar(a+b) using a_b and b_b as input.

### W.3 NOT gate
**Q:** Implement the `not` gate using delay logic. How did you implement this gate?

**A:**
We simply swapping the wire of a and a_b to get the result.

### W.4 Digital readout gate (`DigitalReadOutGate`)
**Q:** Implement the digital readout gate. This gate should remember if it saw a pulse or not.

**A:**
Implemented. It has a internal state to document whehter a PULSE has arrived or not.

### W.5 Encodings
**Q:** Execute the completed implementation on a few digital values. What delay-based encoding does a digital "1" output correspond to? What does a digital "0" correspond to? What states are invalid in the current digital value encoding?

**A:**
- Digital "1": A pulse is detected on the positive wire, and no pulse is detected on the negative wire.
- Digital "0": A pulse is detected on the negative wire, and no pulse is detected on the positive wire.
- Invalid states: Pulses apprear on both positive and negative wires. Or no pulse arrives on either of the wire even after the measurement window ends.

Test results for `(X | not Y) and (Z | X) and (Z | Y)` (`delay_digital.py`, each input run 3 times with random pulse segments):

| X | Y | Z | Expected | Observed |
|---|---|---|----------|----------|
| 0 | 0 | 0 | 0 | 0 |
| 0 | 0 | 1 | 1 | 1 |
| 0 | 1 | 0 | 0 | 0 |
| 0 | 1 | 1 | 0 | 0 |
| 1 | 0 | 0 | 0 | 0 |
| 1 | 0 | 1 | 1 | 1 |
| 1 | 1 | 0 | 1 | 1 |
| 1 | 1 | 1 | 1 | 1 |

### W.6 Fresh input signals
**Q:** Why is it necessary to create a fresh input signal for every usage of every variable? What would happen if you reuse the same input for multiple gates?

**A:**
In the implementation, each gate only has one output wire, and a second add_wire from the same source replaces the first one. As in real hardware, on pulse can trigger only one gate unless a splitter is added. 

### W.7 Circuit reset
**Q:** What would happen if you don't reset the circuit between executions? Why is a circuit reset operation necessary for delay-based digital logic, but not necessary for conventional digital logic?

**A:**
The delay gate preserves internal states to indicate whether the gate has fired or has seen a PULSE. If not reset properly, the internal states caused by previous patterns will affect the result of the current pattern, producing incorrect result (ex: no pulse or incorrectly output a pulse)

For conventional digital circuit, the combinational logic's output is always a function of its current inputs, so no reset is needed. (But we still need to reset the sequential registers if they do not go back to their initial state after use).
