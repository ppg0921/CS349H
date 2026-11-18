# Goal

Build a simulator and mapper for a quantized neural network on a ReRAM accelerator. The mapper assigns weight blocks to physical arrays and schedules their reads to minimize single-inference latency under a user-specified classification accuracy-loss budget. The simulator accounts for array-level errors and the extra voltage drop when concurrent reads draw current through a shared read-voltage supply.

Given placement and schedule `(p, s)`, the objective is to minimize `T(p, s)` subject to `A_SW - A_HW(p, s) <= epsilon`. Here `A_SW` is the quantized software classifier's accuracy, `A_HW` is its simulated hardware accuracy on the same labeled inputs, and `epsilon` is in percentage points. A software accuracy of 90% and a budget of 1 percentage point require at least 89% hardware accuracy.

This plan is based on Sections 2–5 of `CS349_Research_Proposal.pdf`. Start with Steps 1–3 and get the two-block example running. Use the defaults below for the prototype and keep hardware assumptions configurable. Decisions marked open at the end still need to be made for the full experiments.

## Implementation steps

### 1. Describe the hardware, workload, and schedule

- Record physical array IDs, dimensions, the array budget, nominal read voltage, and the resistive supply network with the supply node for each array. Use volts, amperes, and ohms for circuit calculations.
- Record weight blocks, their input and output index ranges, the reads that use them, and the dependencies between operations. A placement maps block IDs to physical arrays. A schedule groups read IDs into slots.
- Start with fixed blocks, one resident block per array, at most one read per array per slot, and one read per block multiplication. Give each slot a common duration for the toy example. For the first classifier experiment, choose a model and array count that let all blocks remain resident during inference. Choose the physical placement and schedule before inference and use them for every input.
- Verify that every block fits its array, every required read is scheduled once, and consumers wait for the needed conversions and partial sums. A move to an occupied array requires a legal swap or another valid reassignment. Count physical arrays consumed by encoding when adding differential or bit-sliced weights.

### 2. Implement shared supply voltage drop

Represent the read supply as an ideal source with resistive edges. For a tree, the coupling resistance `R[i,j]` is the sum of the resistances on the path segments shared by the source-to-array paths for `i` and `j`. The diagonal includes the full path to that array. For each slot, form a current vector over physical arrays, with zero current for idle arrays in the prototype.

```text
delta_v = R @ i_nominal
v_local = v_nominal - delta_v
```

Estimate `i_nominal` using the input voltages and programmed conductances at the nominal rail. This is the proposal's first-order, settled-voltage approximation. For the toy current-mode array, use a zero column reference and nonnegative conductances and row voltages. With `G[out, in]`, the nominal column currents are `G @ v_rows_nominal` and the load current is their sum. For the classifier, define the rail load from the physical encoding and circuit. For example, both conductance branches in a differential encoding may draw current even when their signed output difference is small.

Use four array locations, two on each branch, and place two independent read blocks. Set the common trunk resistance to 1 ohm and each branch resistance to 4 ohms. With no additional tap resistance, the resistance matrix has these entries.

```text
R = [[5, 5, 1, 1],
     [5, 5, 1, 1],
     [1, 1, 5, 5],
     [1, 1, 5, 5]] ohms
```

At 200 microamperes per active array, the predicted drop at each active array is 1.0 mV when reading alone, 2.0 mV when both reads share a branch, and 1.2 mV when the reads use different branches. At zero supply resistance, the predicted drop is zero regardless of overlap. These are synthetic checks of the equations. Flag cases in which the first-order result places a rail outside the valid operating range.

For a concrete MVM in this fixture, give each block two inputs and two outputs, set each conductance to 250 microsiemens, and drive both rows at 0.2 V from a nominal 0.2 V rail. Each column then draws 100 microamperes at nominal voltage. A synthetic 0.8% per-read current-error limit permits sequential reads and concurrent reads on different branches. Concurrent reads on the same branch exceed that limit. Use pre-ADC currents for this check.

### 3. Implement and validate a single read

1. Use NumPy to compute an ideal current-mode MVM and apply a fixed ADC quantizer. Keep the ADC range and digital scaling fixed across the comparison. For a read at array `i`, scale its nominal **DAC output voltages** by `v_local[i] / v_nominal` before computing the column currents. Compare rail voltage, pre-ADC column current, and ADC codes for the three fixture schedules.
2. Compare the approximation with a small SPICE circuit that uses the same resistances, source voltage, and conductance loads. Hold array A's input fixed and vary array B's input and whether B reads in the same slot. SPICE solves the currents and voltages together. Compare the change at A in both models, using the same fixed ADC quantizer on their outputs. Sweep resistance and load to see where the nominal-current approximation becomes inaccurate.
3. When adding CrossSim, pin the version or commit and prototype the injection point on one read. Apply the rail scaling after DAC conversion and before array computation, with the ADC reference and output scaling fixed. Check that unity scaling reproduces the original output and that reduced swing changes the pre-ADC signal as expected. Use CrossSim for local array nonidealities and keep physical placement, shared supply coupling, and timing in the external evaluator. Record any mismatch between the simulated read path and the assumed circuit.

### 4. Connect the evaluator to a classifier and timing model

Choose one small quantized image classifier with at least one layer that spans multiple arrays and offers independent reads. Establish its quantized software accuracy first. In the hardware evaluator, execute each slot using its active arrays, evaluate their read voltages and outputs, then reconstruct the layer output. Sum partial results from input-dimension partitions and concatenate outputs from output-dimension partitions. Preserve the intended quantization and scaling when passing values to the next layer.

Keep accuracy simulation and timing as separate calculations. Estimate single-inference completion time from the schedule, including read, conversion, and accumulation costs where they affect completion. Keep the timing assumptions identical for every method. Record per-slot rail drops and per-block output errors to help explain schedule decisions. Use a fixed labeled search set to score candidates and a disjoint test set for final results.

### 5. Implement Stage 1, scheduling with fixed placement

- Build a legal sequential schedule as a reference and an earliest-legal schedule as an overlapping candidate. On the two-block fixture, enumerate legal schedules so you can check the heuristic against an exact answer.
- If a schedule exceeds the accuracy budget, try separating reads that share a heavily loaded path. Rank candidate moves by estimated drop reduction and added time. Retain the best feasible schedule found. During repair, accept moves that reduce the budget violation so the search can reach feasibility in multiple steps.
- If a schedule meets the budget, try overlapping independent reads in earlier slots. Rank by estimated latency savings and use the estimated increase in voltage drop to prioritize moves with similar savings. Evaluate shortlisted moves with the full accuracy simulator on the search set before accepting them.
- Use a deterministic tie-break and a finite candidate or evaluation budget. Return the fastest feasible schedule found or an explicit infeasible result if the search finds none.

### 6. Implement Stage 2, placement refinement

Use the overlapping groups that Stage 1 had to separate as placement candidates. Compare a block's isolated output error with its error when the other reads in the group are active, using the same input and weights. If overlap adds substantial error, consider moving the block to a legal location that shares less supply resistance with the other reads. Rank candidate locations using their predicted drop under that group. Rerun Stage 1 for each shortlisted placement, then compare the resulting accuracy and latency.

For the first version, keep the partition fixed, as in Section 2 of the proposal. If isolated error remains high and is attributable to local loading, block splitting is a possible later extension. Supporting it requires making partitioning a decision variable and accounting for the physical capacity, reads, conversions, and any extra accumulation it introduces.

### 7. Run the comparison

For each topology, resistance setting, and accuracy budget, run all methods on the same hardware model, classifier, and search inputs.

1. For the **fixed-placement concurrency cap**, sweep the allowed number of concurrent reads and select the fastest schedule that meets the budget on the search set.
2. For **Stage 1 only**, run the scheduling heuristic on the same initial placement.
3. For the **full method**, run scheduling and placement refinement from that initial placement.

Evaluate each selected configuration once on the held-out test set. Report the latency, accuracy loss in percentage points relative to quantized software on the same inputs, and whether the test loss meets the budget. Compare speedups only where both configurations meet the same budget. A test-set violation is a result to report. Record search cost, such as the number of candidate evaluations, to make the heuristic comparison interpretable.

Start with the branched topology, which gives the mapper a placement choice. Add a common-trunk case to see whether the benefit depends on topology. Sweep segment resistances and derive a new coupling matrix for each setting. Treat the resistance settings as sensitivity experiments until chip-specific values are available.

## Open questions

| Decision | What still needs to be specified |
|---|---|
| **Partitioning scope** | Will Stage 2 only move or swap fixed blocks, or also split them? If splitting is included, which split shapes are legal and how do they change resource use? |
| **Array model and precision** | Which array dimensions, conductance range, signed encoding, input representation, ADC precision, and ADC full-scale range will the classifier use? How many physical arrays and read slots does a logical block require? |
| **Supply parameters** | Can layout extraction, measurements, or published data justify a range of segment resistances? Which rails are actually shared, and does the ADC reference track the read rail on the target circuit? |
| **Accuracy of the approximation** | Over which load and resistance ranges does nominal-current estimation agree with SPICE? If the current changes appreciably with droop, should the evaluator iterate current and voltage to convergence? |
| **CrossSim integration** | Which read path and configuration support injecting the actual row-voltage swing with fixed quantization and scaling? How will the local array model and the shared supply model account for each resistance once? |
| **Timing and resource model** | What costs do read slots, conversions, partial-sum accumulation, and inter-array communication have? Can they overlap? What policy applies if the model exceeds the resident array budget? |
| **Search and baselines** | What candidate limits and stopping criteria keep the search tractable? What initial placement and tie-break rule should all methods share? |
| **Workload and accuracy budget** | Which classifier, dataset, quantization, labeled search/test split, and accuracy budgets will be used? How much accuracy changes between sequential and maximum legal overlap under plausible resistance assumptions? |

[CrossSim source and documentation](https://github.com/sandialabs/cross-sim)
