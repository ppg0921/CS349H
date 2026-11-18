# ReRAM shared-supply mapping and scheduling: prototype

Implements Steps 1–4 of `RERAM_IMPLEMENTATION_PLAN.md`, a first pilot of the
open question "how much accuracy changes between sequential and maximum legal
overlap" (Step 4, differential encoding), and **option 2**: a more realistic
read path (bit-serial inputs, digital-offset encoding, rows per read, IR-drop
pre-distortion) with a second pilot, and the **mapper** (Steps 5–7: row
split, placement and schedule search under a supply-loss budget, on
user-supplied JSON topologies) with its comparison over 3 encodings, 4
topologies, 5 feed resistances and 3 budgets (results in the Mapper
section).

## Layout

| Path | Contents |
|---|---|
| `reram_sim/hardware.py` | Physical arrays, resistive supply tree, coupling matrix `R`, `branched_chain` topology generator |
| `reram_sim/workload.py` | Blocks, reads (bit planes, row groups), placement, schedule, legality checks, sequential / earliest-legal / staggered schedules, MLP partitioning |
| `reram_sim/supply.py` | Rail drop: first-order (proposal Eq. 3) and exact linear solve |
| `reram_sim/adc.py` | Fixed-reference ADC quantizer |
| `reram_sim/toy.py` | Toy current-mode arrays and the two-block fixture |
| `reram_sim/spice.py` | ngspice netlists of the same circuit |
| `reram_sim/physics.py` | Array physics configuration, the three weight encodings, mapping top (`g_top`), target conductances |
| `reram_sim/backends.py` | CrossSim backend (pinned commit), rail-scaling hook, effective-matrix extraction and cache, IR-drop pre-distortion |
| `reram_sim/qmlp.py` | Exported 4-bit MLP, data splits, integer software reference (A_SW) |
| `reram_sim/evaluator.py` | Hardware accuracy evaluator (slot by slot, offset removal after the ADC) |
| `reram_sim/timing.py` | Latency model |
| `reram_sim/topology.py` | JSON topology files (array size, read rail, supply tree) → `Hardware` |
| `reram_sim/mapper.py` | Mapper: row candidates, rail score, placement climb, serialization, cleanup; `cap_sweep` and `serialize_only` baselines |
| `topologies/` | Example topology files: `4x4`, `2x8`, `4x4_independent`, `16_supplies` |
| `scripts/` | Experiments, one per step (see below); `diag_*.py` are the diagnostics behind the option-2 decisions |
| `tests/` | 100 pytest checks |
| `results/` | CSV / JSON / PNG outputs: `step3/`, `step4/` (first pilot), `option2/`, `mapper/` |

## Running

The environment is the `reram349` conda env (Python 3.11, numpy, scipy,
pandas, matplotlib, CPU PyTorch, ngspice, CrossSim 3.2.1 at commit `b1f4755`).

```bash
PY=~/miniconda3/envs/reram349/bin/python
$PY -m pytest -q tests                       # 100 tests, ~7 s
$PY scripts/step3_fixture_and_spice.py       # Step 3.1-3.2 -> results/step3/
$PY scripts/train_classifier.py              # QAT model -> results/model/ (~1.5 min)
$PY scripts/step4_characterize.py            # Step 3.3/4 checks -> results/step4/characterization.json (~3.5 min)
$PY scripts/step4_pilot.py                   # first pilot -> results/step4/pilot*.{csv,json} (~1.5 min)
$PY scripts/step4_plots.py                   # figures -> results/step4/*.png

# option 2
$PY scripts/option2_floor.py                 # floor go/no-go, full range -> results/option2/floor.json (~18 min cold)
$PY scripts/option2_headroom.py offset_digital offset_unit differential   # mapping-top sweep -> headroom_<enc>.json
$PY scripts/option2_floor.py offset_digital=0.9 offset_unit=0.9 --out floor_headroom
for e in offset_digital differential offset_unit; do  # pilot, one process per encoding (38-43 min each)
  $PY scripts/option2_pilot.py offset_digital=0.9 offset_unit=0.9 --only $e &
done; wait                                   # -> results/option2/pilot_<enc>.csv
$PY scripts/option2_plots.py                 # figures -> results/option2/*.png

# mapper (Steps 5-7; details in the Mapper section)
for e in offset_digital differential offset_unit; do $PY scripts/mapper_compare.py --warm --enc $e & done; wait
# then 24 jobs (encoding x topology, main + split variant), 6 at a time (~1.2 GB each), about 50 min in all
$PY scripts/mapper_compare.py --enc offset_digital --topo 4x4 --tag offset_digital_4x4   # main, x 12
$PY scripts/mapper_compare.py --enc offset_digital --topo 4x4 --tag offset_digital_4x4 \
    --method full --array-split                                                          # variant, x 12
$PY scripts/mapper_compare.py --merge <the 12 tags>          # -> results/mapper/compare.csv, runs.jsonl
$PY scripts/mapper_compare.py --merge <the 12 tags> --array-split   # -> results/mapper/with_array_splits/
$PY scripts/mapper_plots.py                  # figures -> results/mapper/*.png
$PY scripts/mapper_split_floor.py offset_digital   # no-drop split floor per chip -> results/mapper/split_floor_*.csv
```

`enc=s` sets the mapping top of an encoding (see "Headroom" below). "Cold"
means an empty `cache/`, where every pre-distortion solve and M_eff
extraction has to run first; with the cache filled, the headroom sweep takes
about a minute per encoding.

## Modeling decisions

Choices shared by every experiment. Option 2 changes some of them; see
"What option 2 changes".

| Item | Choice | Note |
|---|---|---|
| Workload | Fashion-MNIST, MLP 784-128-10 | QAT: 4-bit signed weights (learned step), 4-bit unsigned inputs and hidden activations (learned clip). A_SW = 89.20% (search) / 88.46% (test) |
| Splits | train 60k; search = first 2,000 test images; test = remaining 8,000; ADC calibration = first 5,000 training images | |
| Arrays | 128×128, G 1–39 µS, V_read = V_nom = 0.2 V | CrossSim's NeuRRAM-fitted error model caps G_max at 39.26 µS |
| Encoding (Step 4) | Differential column pairs in one array (one-sided); 4-bit weight → 8 levels/device (3 bits/cell) | 15 blocks: layer 0 = 7 input × 2 output partitions, layer 1 = 1 |
| Inputs (Step 4) | Amplitude DAC, one read per block multiplication; DAC swing follows the local rail | |
| ADC | 8-bit per output, fixed range per block = 99.9th percentile of ideal outputs on calibration data | the percentile choice moves the floor by less than the noise |
| Within-array effects | CrossSim: RRAMWan programming error, 1 Ω/segment row and column wire resistance, full 128×128 array simulated (unused cells at G_min) | read noise and nonlinear I–V are off |
| Programming-error seed | Tied to the block, not to the array it is placed on | moving a block in Stage 2 cannot look good just because a new error sample is luckier |
| Rail load estimate | Σ_rows v_r · Σ_cols G from target conductances at V_nom | proposal's estimator; every device on an active row draws current |
| Rail solve in evaluator | **Exact** linear solve (default); first-order available | Step 3.2 shows first-order error ≈ drop fraction; see the first pilot |
| Warn / invalid flags | drop > 2% / drop > 50% or v ≤ 0 | the plan had no definition; 2% is where first-order error reaches ~2% |
| Topology | `branched_chain(K, n, r_trunk, r_branch, r_tap)`; pilots use r_trunk = r_branch = r0, r_tap = r0/4 | r_tap = 0 gives a star; K = 1 gives a common trunk. The mapper reads JSON topology files instead (see "Mapper") |
| Timing | t_read = 100 ns per slot, t_acc = 5 ns per partial-sum add (serialized per output partition), t_post = 10 ns | identical for every method |

## How CrossSim is used: the effective-matrix cache

**Problem.** CrossSim's wire-resistance model is an iterative circuit solve.
At the solver tolerance we need (below), one 128×128 block costs about 15 ms
per input image. One evaluation on the search set (15 blocks × 2,000 images)
would take about 7 minutes, and the search needs hundreds of evaluations.

**Key fact: a programmed array is a linear circuit.** The cells are ohmic
resistors, the wires are resistors, the row drivers are voltage sources and
the columns are held at virtual ground. Every current in such a circuit is a
linear function of the driving voltages. So for one programmed array there is
one fixed matrix `M_eff` with

```
y = M_eff @ x        for every input vector x
```

`M_eff` contains everything CrossSim models inside the array: that array's
programming error and the voltage lost along its row and column wires. It
equals the ideal weight matrix only when both effects are off.

**Extraction.** Column k of `M_eff` is the array's response to unit vector
e_k (only row k driven at full scale). `CrossSimBlock.effective_matrix()`
sends all 128 unit vectors to CrossSim in one batched call. That costs about
2 s per block, once per (block, chip seed, physics setting).

**Use.** Every later read, at any input and any rail scale α from the supply
model, is evaluated as `α · (x @ M_eff.T)` in NumPy. The supply drop is
applied after extraction, which is valid for the same reason: scaling every
DAC output by α scales every current by α in a linear circuit. Bit-serial
reads are the same with x = one input bit per row. A full search-set
evaluation takes about 0.2 s (Step 4) to 1.5 s (option 2, 32 rows per read)
instead of minutes.

**What is cached.** Each `M_eff` is written to `cache/meff_<hash>.npy`. The
hash covers the block's integer weights, the programming-error seed, every
`ArrayPhysics` field, the CrossSim commit and the solver settings, so changing
any of them forces a fresh extraction. Pre-distorted arrays add a tag to the
hash, and the pre-distortion solves have their own cache (see "IR-drop
pre-distortion"). Delete `cache/` (about 110 MB now) to force everything to
be re-extracted.

**When it would be wrong.** The cache is exact only while the array is linear
and its state stays fixed. It would break with:
- nonlinear cell I–V (CrossSim's `nonlinear_IV`);
- random read noise sampled inside the array on every read;
- input-dependent DAC errors;
- conductance drift between reads.

All of these are off. Lumped read noise, which is added to the output, could
be added on top of `M_eff` without breaking the method.

**Solver tolerance.** CrossSim's default parasitic-solver stop condition is
an absolute error of 1e-3 in normalized volts, capped at 100 iterations. A
unit-vector probe causes only a tiny wire drop, so the solver stops after
too few iterations, and an `M_eff` extracted at the default tolerance was
0.7% off the fully converged circuit. Direct reads at the default tolerance
were 0.016% off. `backends.py` therefore sets the tolerance to 1e-10 with up
to 5,000 iterations for every CrossSim call.

**Weight range.** CrossSim's default `weights.percentile = 1.0` derives the
conductance range of a core from that block's own largest |w|. A block
without a ±7 entry would then be stretched to the full device range and
programmed with different conductances than the encoding says.
`backends.crosssim_params` sets the percentile to `None` and the range to
±w_max. Every block of the current model spans ±7, so this did not change any
result, but it would for other weights.

**Validation.** On real blocks with real images and random α in [0.9, 1],
`α · M_eff @ x` matches direct CrossSim reads with the rail hook installed to
within 1.1e-9 of full scale (`results/step4/characterization.json`). Tests
check the same for every encoding, for pre-distorted arrays and with headroom
(`tests/test_step3_crosssim.py`, `tests/test_option2.py`).

**Rail-scaling hook (plan Step 3.3).** `CrossSimBlock` wraps
`BalancedCore.dac.mvm.convert`. The array therefore receives the DAC output
times α, after conversion and before the array computation. CrossSim's own
ADC is disabled, and our fixed ADC is applied outside it, so the ADC
reference and output scaling are unchanged. Tests confirm two things:
- with α = 1 the output is identical to the unhooked CrossSim output;
- with reduced swing the pre-ADC signal is α times the original (to 1e-9),
  including when wire resistance and programming error are on.

**Mismatches between CrossSim's read path and the assumed circuit:**
- Supply resistance up to each array's drivers is modeled only externally.
  CrossSim's `Rp_row_terminal` and `Rp_col_terminal` are set to 0, so each
  resistance is counted once.
- CrossSim returns only the differential (G⁺ − G⁻) or offset-corrected
  output. The rail load is therefore estimated from target conductances, not
  from the currents CrossSim solves for. Wire resistance makes the real load
  slightly smaller, so the estimate is slightly pessimistic.
- CrossSim simulates the block's own 128×128 array. Neighboring arrays share
  only the external supply.

## Validation summary

| Check | Result |
|---|---|
| Fixture `R` matrix | equals the plan's matrix; the shared-path rule equals nodal analysis (inverse Laplacian) on random trees |
| Fixture drops | 1.0 / 2.0 / 1.2 mV (first-order); 0.995 / 1.980 / 1.193 mV (exact = ngspice) |
| Fixture current error vs 0.8% limit | sequential 0.5% ✓, different branches 0.6% ✓, same branch 1.0% ✗ |
| Fixture ADC codes (10-bit, 0.125 µA LSB) | nominal 800 → 796 / 795 / 792 (first-order = exact = ngspice) |
| Exact solve vs ngspice | ≤ 1.3e-13 V over the 224-point sweep |
| First-order accuracy (Step 3.2) | error of the total drop ≈ the drop fraction: within ~1–3% below 1.5% drop, ~10% at 5% drop; the error in the change B causes at A is ~1.5–3× larger |
| Ideal CrossSim vs NumPy | match to float precision |
| Ideal hardware vs software | same logits to 1e-4 with a 24-bit ADC (tests) |
| Ideal bit-serial hardware vs software | same logits to 1e-5 with a 30-bit ADC, every encoding, all rows or row groups of 8 (small test model) |
| Uniform drop | a pure gain for differential and unit column; amplified under digital offset (test) |
| Pre-distortion, nothing clipped | M_eff matches the ideal matrix to < 1e-3 weight units; cells outside the block stay at G_min (test) |
| Pre-distortion, cells clipped | unclipped cells < 1e-3, clipped cells > 1e-3, mean error at least 3× smaller than as-is (test) |
| M_eff of pre-distorted / headroom arrays, full physics | matches direct CrossSim reads at random α to < 1e-8 of full scale (tests) |
| Headroom mapping | integer weights read back exactly in weight units at g_top < G_max (test); cache keys without headroom are unchanged (test) |
| Topology files | `4x4.json` / `2x8.json` reproduce `branched_chain` exactly at three scales; independent supplies have zero coupling; star / chain / explicit nodes give the hand-computed matrix; 12 kinds of bad file are rejected (tests) |
| Rail score | equals the mean of Σ c_j I_j drop_j computed from the evaluator's own read currents (exact ADC); the block-matrix form equals it for any placement; `cross` is the change of the slot score when a read leaves (tests) |
| Mapper (small model, ideal arrays) | the budget holds on the worst search chip (n_sim counts mappings, not chips); no resistance → max overlap with no moves; a budget that needs serialization is met, the result is legal, and full ≤ serialize_only ≤ cap_sweep in latency; an unreachable budget is reported infeasible; serialization ends fully sequential when nothing suffices; cleanup dissolves slots that are not needed; row candidates are ordered by latency and skip splits that need more arrays than exist; supply loss is measured against the unsplit floor (tests) |

## First pilot (Step 4, differential, multi-level inputs; results/step4/)

**Accuracy floor, with no supply drop, search set:** 1.15 / 0.50 / 1.15 pp
for chip seeds 0 / 1 / 2. Programming error alone costs 0.55–1.0 pp,
wire resistance alone 0.35 pp, and the 8-bit ADC alone about 0.

**Load per read:** 4–7 mA mean and about 20 mA worst case for a full layer-0
block, 0.4 mA for the 16-row block, and 2.5 mA for layer 1. The 14
concurrent layer-0 reads together draw about 71 mA on average.

**Latency:** sequential 1,530 ns; cap 2: 830 ns; cap 4: 530 ns; cap 7:
345 ns; maximum overlap 260 ns, which is 5.9× faster than sequential.

**Accuracy vs. supply resistance** (`pilot_loss_vs_r0.png`,
`pilot_overlap_penalty.png`):

- **Up to about 3% mean rail drop (r0 ≤ 0.03 Ω), schedule makes no measurable
  difference.** The overlap penalty is within ±0.45 pp, against paired
  standard errors of 0.2–0.25 pp. Its sign varies by chip seed, so it is
  noise: tiny gain changes flip a few borderline images.
- **At r0 = 0.1 Ω (9.5% mean, 25% worst-case drop) a small penalty
  appears.** Maximum overlap costs +0.15 / +0.45 / +0.90 pp more than
  sequential across the three seeds (paired SE about 0.3 pp).
- **At r0 = 0.3 Ω (23% mean, 52% worst case; outside the valid range) the
  penalty is robust:** +1.35 to +1.55 pp. Placement matters here.
  Alternating branches loses 1.60 pp against 2.70 pp for filling one branch
  (seed 0, maximum overlap), which is the effect Stage 2 targets.
- **Gain mismatch is not the main mechanism here.** Giving every image the
  layer-mean α loses about as much as the actual α (2.50 vs 2.70 pp at
  r0 = 0.3). At large drops the uniform part also hurts, because the digital
  bias and the requantization thresholds do not scale with α.
- **First-order vs exact rail:** they agree up to about a 10% drop. At
  r0 = 0.3 first-order predicts a 32% drop (exact: 23%) and 4.15 pp loss
  (exact: 2.70 pp).
- Two branches with "fill" equals a common trunk with "fill", because both
  use taps 0–14 of a single wire; it serves as a sanity check.

**Conclusion.** With differential encoding a rail drop is a pure gain, so the
trade-off Stage 1 and Stage 2 search over only appeared at 10–25% drops, near
the edge of where a linear, rail-proportional driver model is believable.
Diagnostics (`scripts/diag_uniform_gain.py`, `scripts/diag_offset_encoding.py`)
showed that the uniform part of the drop, not mismatch between blocks, causes
the loss, and that bit-serial inputs alone do not raise the sensitivity but a
digitally removed offset does. This led to option 2.

## Option 2: a more realistic read path (results/option2/)

### What option 2 changes

| Item | First pilot | Option 2 |
|---|---|---|
| Inputs | amplitude DAC, one read per block | **bit-serial**: one read per input bit (4 per block, LSB first); a row is at V_read or 0; partial sums are shift-added digitally |
| Encoding | differential | **digital offset** (main case), differential (contrast), unit column (control); see below |
| Outputs per array | 64 (column pairs) | 128 for the offset encodings (8 blocks: layer 0 = 7, layer 1 = 1); 64 for differential (15 blocks) |
| Rows per read | all rows of the block | 128 / 64 / 32: fewer enabled rows draw less current per read but need more reads |
| Schedules | sequential, cap k, max overlap | sequential, cap 2, cap 4, max overlap, and **staggered**: the slots of max overlap, but each block's bit-plane order is rotated so blocks that share a slot apply different input bits |
| Read time | 100 ns per read | 100 ns per read, i.e. per bit plane |
| In-array IR drop | uncorrected | corrected by **conductance pre-distortion** (published method, below) |
| Mapping range | G_min–G_max | G_min–g_top with **g_top = G_min + s (G_max − G_min)**: s = 0.9 for the offset encodings, 1.0 for differential |
| Topology | two branches / common trunk | 4×4 (4 branches × 4 arrays) and 2×8; r0 ∈ {0.001, 0.003, 0.01, 0.03} Ω |
| Placement | fill / alternate | packed (block i on array i, fills a branch first) / spread (round-robin over branches) |

### The three encodings

With dG the conductance step of one level and x_r ∈ {0, 1} the input bit
of row r, in weight units (one level = 1):

| Encoding | Cells per weight | Stored | Offset removal | Read at rail scale α |
|---|---|---|---|---|
| `differential` | 2 (G⁺, G⁻ in one array) | G⁺ = G_min + max(w, 0) dG, G⁻ = G_min + max(−w, 0) dG; dG = (g_top − G_min)/7 | analog (G⁺ − G⁻) | α Σ x w: a pure gain |
| `offset_digital` | 1 | G = G_min + (w + 7) dG; dG = (g_top − G_min)/14 | the analog output is Σ x (w + c) with c = 7 + G_min/dG (7.37 at s = 1, 7.41 at s = 0.9); c Σ x is computed from the input bits and subtracted after the ADC (CrossSim's `DIGITAL_OFFSET`) | α Σ x w − (1 − α) c Σ x: **the error includes the whole offset** |
| `offset_unit` | 1, plus one zero column per array (128×129) | as `offset_digital`; the extra column stores w = 0 | the digitized unit column is subtracted (CrossSim's `UNIT_COLUMN_SUBTRACTION`) | α Σ x w: a gain, because the unit column sees the same rail |

Digital offset uses half the columns of differential, which is why it is the
main case. The unit column is the control: it has the same cells as digital
offset and differs only in how the offset is removed.

**How much the offset amplifies a drop (worked numbers).** For the MSB plane
of a layer-0 block (calibration images), about 35 of the 128 rows are active.
The signal Σ x w has an RMS of 37 weight units, but the analog value the
array produces, Σ x (w + c), has an RMS of 358 units. A 1% drop removes 1% of
358 ≈ 3.6 units, about 10% of the signal. Under differential encoding the
same drop removes 1% of 37 ≈ 0.37 units, i.e. 1% of the signal. Over the four
planes the ratio is 9.0–9.6×.

**Load.** Every offset cell sits around mid-range (w = 0 is stored at 7
levels, about 18 µS), so every column draws current. A layer-0 plane read
draws 13.9 mA on average at 128 rows (s = 0.9), against 4.7 mA for a
differential block. Differential needs twice the blocks, though, so the whole of layer 0
draws 97 mA (offset) vs 66 mA (differential) when all its reads overlap. The
difference in sensitivity comes from the amplification, not from the load.

### Floor go/no-go: in-array wire IR drop

Before any supply experiment, the floor (loss with no supply drop, α = 1) of
digital offset had to be ≤ 3 pp (mean of 3 chips). With the integer weights
programmed as they are, it was **79 pp** (`results/option2/floor.json`):
wire resistance alone costs 79.35 pp, programming error alone 2.3–2.75 pp.
The 1 Ω/segment row and column wires attenuate the current of the far cells,
by about 18% on average and by up to 32% for the worst cell
(`scripts/diag_option2_floor.py`). For digital offset this is the same
amplification as a supply drop, except that it is static and differs from
cell to cell. The same wires cost differential only 0.1 pp and the unit
column 41 pp.

### IR-drop pre-distortion

**Method.** Program each array not with the target conductances but with
values chosen so that the array's effective matrix, with the wires, equals
the ideal matrix. This is the established remedy for in-array IR drop:
Liu et al., ICCAD 2014 ("recall compensation", a least-squares fit of the
programmed conductances); Hu et al., DAC 2016 (the Dot-Product Engine's
conversion of the target matrix to programmed conductances); Crafton et al.,
ISCAS 2022 (IR-drop-aware write-verify). Calibration-only alternatives, such
as one global digital factor from reference columns (Joshi et al., Nat.
Commun. 2020) or per-channel digital gain/offset (Le Gallo et al., Nat.
Electron. 2023), target drift and channel gain, not position-dependent wire
drop, so they were not used.

**Algorithm** (`backends.predistort`). With T the ideal matrix and P the
programmed values in weight units:

```
P = integer weights
repeat (at most 25 times):
    M = M_eff(P)                       # CrossSim, wire resistance on, ideal devices
    a = M / (P + c)                    # each cell's attenuation (offset encodings; a = 1 for differential)
    P = clip(P + (T - M) / a, lo, hi)  # one Newton step per cell
until |T - M| < 1e-3 on every cell that is not clipped
```

**Worked example.** A far cell with attenuation a = 0.68 storing w = 3 must
deliver T = w + c = 10.37 units. It delivers a (P + c), so it needs
P + c = 10.37 / 0.68 = 15.25, i.e. P = 7.88. That is above w_max = 7
(G_max) at s = 1, so the cell is clipped. A cell with the typical
attenuation 0.82 needs P = 10.37 / 0.82 − 7.37 = 5.28, which is reachable.

**Why iterate.** Raising one cell's conductance raises the current in the
wires it shares with other cells, which changes their attenuation. Each
step re-extracts M_eff. Every block converged in at most 6 iterations.
Only the block's own cells move; unused cells stay at G_min.

**When it is solved, and how it is cached.** The solve uses ideal devices
(no programming error): a chip computes the converted targets once and then
write-verifies them, so the programming error of each chip is applied after
the solve by programming P with that chip's seed. P therefore does not depend
on the chip seed, and one solve serves every chip. It costs 5–7 M_eff
extractions, about 15–30 s per block. P is stored in `cache/pred_<hash>.npz`,
together with the solve's summary (iterations, clipped cells, errors). The
hash covers the block's integer weights, every physics field except the
programming-error model (which is off during the solve), including g_top,
the CrossSim commit, the solver settings, and a tag with
`PREDISTORT_VERSION`, the tolerance and the iteration cap. Changing the
algorithm or any of these settings therefore forces a fresh solve. The
chip's M_eff for a pre-distorted array is cached as usual, with a
`predistort` tag in its hash, so pre-distorted and as-is matrices never mix.

**What it does not change.** Pre-distortion is solved at the nominal rail. A
shared-supply drop still scales the whole analog current, offset included,
so the amplification of the supply drop is untouched, as intended. The rail
load estimate stays valid: pre-distortion restores each column's current to
its target, and by Kirchhoff's current law the current drawn from the rail
equals the sum of the column currents (clipped cells make the estimate
slightly pessimistic).

### Headroom (mapping top g_top) and the selection rule

With the full device range, pre-distortion clips 13.4% of the offset cells,
and the floor is 5.25 pp: still NO-GO. **Headroom** maps the 15 levels to
[G_min, g_top] instead of [G_min, G_max], which leaves G_max − g_top for
boosting far cells. CrossSim is still configured with the device range;
`physics.to_crosssim` converts weight units (offset: u = −7 + s (P + 7);
differential: u = s P) and reads are scaled back by 1/s. The cost is a
smaller dG. Programming error is roughly fixed in µS, so it grows relative to
one level: the programming-error-only floor rises from 2.48 to 8.72 pp as s
goes from 1.0 to 0.6.

Sweep for digital offset (`option2_headroom.py`; floor = programming error +
wire resistance, pre-distorted, chips 0 / 1 / 2):

| s | g_top | cells clipped | floor (pp) | programming error only (pp) | RMS static error (weight units) | layer-0 plane read |
|---|---|---|---|---|---|---|
| 1.0 | 39.0 µS | 13.4% | 5.15 / 5.40 / 5.20 (5.25) | 2.48 | 0.914 | 15.3 mA |
| **0.9** | 35.2 µS | 7.0% | 2.40 / 2.25 / 2.10 (**2.25**) | 3.15 | **0.778** | 13.8 mA |
| 0.8 | 31.4 µS | 1.8% | 2.90 / 2.60 / 3.10 (2.87) | 3.93 | 0.835 | 12.4 mA |
| 0.7 | 27.6 µS | 0.04% | 4.15 / 3.25 / 4.25 (3.88) | 5.85 | 1.008 | 10.9 mA |
| 0.6 | 23.8 µS | 0% | 6.30 / 5.30 / 7.20 (6.27) | 8.72 | 1.234 | 9.5 mA |

The unit column has the same cells and the same RMS error (floor 7.27 / 3.55
/ 4.17 / 6.03 / 8.12 pp). Differential is best at s = 1.0 (0.62 pp, RMS
0.410), getting worse as s shrinks (2.25 pp at s = 0.6). See
`option2_headroom.png`.

**Selection rule.** The rule declared first was "the largest s at which
pre-distortion clips < 0.1% of cells". It picks s = 0.7, with a 3.88 pp
floor (NO-GO), because it ignores the growth of programming error. It was
replaced, after seeing the sweep and with the change approved explicitly, by
the label-free rule **"the s with the smallest RMS static error of
M_eff − ideal over all cells, blocks and chips 0–2"**. That error counts
both clipping and programming error and does not look at accuracy. It picks
s = 0.9 for both offset encodings and s = 1.0 for differential.

**Why the floor with wires (2.25 pp) is below the floor without wires
(3.15 pp) at s = 0.9.** A cell with attenuation a is programmed a factor 1/a
higher, but its programming error δG reaches the output attenuated by a as
well. Relative to the (restored) signal, the error shrinks by about a. The
measured RMS error ratio is 0.82, against a mean attenuation of 0.845.

### Floor at the chosen headroom (results/option2/floor_headroom.json)

Search-set loss vs A_SW, α = 1, 128 rows per read unless stated; chips
0 / 1 / 2 with the mean in parentheses. **GO** (digital offset 2.25 ≤ 3 pp).

| Variant | differential (s = 1) | digital offset (s = 0.9) | unit column (s = 0.9) |
|---|---|---|---|
| 8-bit ADC only | −0.10 | −0.10 | −0.30 |
| programming error only | 1.10 / 0.50 / 0.60 | 3.25 / 2.85 / 3.35 | 7.70 / 1.70 / 3.35 |
| wire resistance only, as-is | 0.10 | 78.75 | 41.60 |
| wire resistance only, pre-distorted | −0.05 | 0.10 | 0.15 |
| both, as-is | 1.00 / 0.60 / 1.45 | 78.50 / 77.95 / 74.40 | 45.05 / 44.65 / 42.70 |
| **both, pre-distorted** | 0.50 / 0.50 / 0.85 (0.62) | 2.40 / 2.25 / 2.10 (2.25) | 6.35 / 1.05 / 3.25 (3.55) |
| both, pre-distorted, 64 / 32 rows (chip 0) | 1.05 / 0.80 | 2.40 / 1.80 | 6.70 / 6.65 |
| cells clipped by pre-distortion | 4.9% | 7.0% | 7.1% |

The unit column's chip 0 is poor because the single unit column's own
programming error shifts every output of its array.

### Pilot results (results/option2/pilot_<encoding>.csv)

Setup: everything above, sweeping encoding × rows per read (128 / 64 / 32)
× topology (4×4, 2×8) × r0 × placement (packed, spread) × schedule. Chip 0
runs every configuration; chips 1 and 2 run the 4×4 topology with
sequential, max overlap and staggered. **Supply loss** = loss − floor of the
same chip, so it isolates what the shared supply costs.

**Latency** (ns; the same for every r0 and placement):

| | sequential | cap 2 | cap 4 | max overlap = staggered |
|---|---|---|---|---|
| offset, 128 / 64 / 32 rows | 3,230 / 6,030 / 11,630 | 2,030 / 3,630 / 6,830 | 1,240 / 2,435 / 4,835 | 860 / 1,655 / 3,255 |
| differential, 128 / 64 / 32 rows | 6,030 / 11,230 / 21,630 | 3,230 / 6,030 / 11,630 | 2,030 / 3,630 / 6,830 | 860 / 1,655 / 3,255 |

Differential needs 60 reads per inference at 128 rows (offset: 32), so its
serialized schedules are about twice as slow. At max overlap both are
limited by the 8 bit planes of the two layers.

**1. Only digital offset loses accuracy to the shared supply**
(`option2_encodings.png`). Supply loss in pp, mean of 3 chips, 4×4, packed:

| rows | r0 (Ω) | mean / peak drop, max overlap | digital offset: sequential / max overlap / staggered | differential (all 3) | unit column (all 3) |
|---|---|---|---|---|---|
| 128 | 0.003 | 0.24% / 0.85% | 0.30 / 0.90 / 0.77 | ≤ 0.05 | ≤ 0.25 |
| 128 | 0.01 | 0.78% / 2.78% | 1.02 / **5.15** / 4.15 | ≤ 0.08 | ≤ 0.25 |
| 128 | 0.03 | 2.31% / 7.92% | 3.47 / **20.48** / 16.82 | ≤ 0.08 | ≤ 0.35 |
| 64 | 0.03 | 1.18% / 4.32% | 1.37 / 8.52 / 6.83 | ≤ 0.02 | ≤ 0.05 |
| 32 | 0.03 | 0.60% / 2.22% | 0.50 / 3.53 / 2.62 | ≤ 0.07 | ≤ 0.15 |

Differential stays flat up to a 4.7% peak drop, because a drop is a gain. The
unit column stays flat too: it has digital offset's cells, but it subtracts
a measured reference column that sees the same drop instead of a computed
offset. That confirms the sensitivity comes from removing a computed
offset. Under digital offset, even sequential is not
free at r0 = 0.03 Ω: a single 14 mA read costs 3.5 pp.

**2. Staggering bit planes cuts the loss by about 20% at the same latency**
(`option2_staggered.png`). The mean drop is unchanged, but the drop on the
MSB plane falls from 2.74% to 2.33% (128 rows, r0 = 0.03 Ω), because the
blocks no longer read their MSB plane in the same slot, and the MSB carries
8× the weight of the LSB.

**3. Placement and topology matter** (`option2_placement_topology.png`,
chip 0, max overlap, 128 rows). At r0 = 0.01 Ω: 4×4 packed 4.30, 4×4 spread
3.05, 2×8 packed 7.35, 2×8 spread 4.20 pp. At r0 = 0.03 Ω: 20.50, 15.25,
31.30 and 19.35 pp. Spreading puts fewer simultaneous reads on each branch;
2×8 has 8 arrays per branch. The 3-chip means confirm spread vs packed at
4×4 (r0 = 0.01: 3.55 vs 5.15 pp at max overlap, 2.78 vs 4.15 pp staggered).

**4. The fastest configuration at each loss level mixes every knob**
(`option2_latency_tradeoff.png`, digital offset, chip 0, 4×4, r0 = 0.01 Ω):

| configuration | latency | supply loss |
|---|---|---|
| 128 rows, spread, staggered | 860 ns | 2.25 pp |
| 128 rows, spread, cap 4 | 1,240 ns | 1.20 pp |
| 64 rows, spread, staggered | 1,655 ns | 0.70 pp |
| 128 rows, spread, cap 2 | 2,030 ns | 0.60 pp |
| 64 rows, spread, cap 4 | 2,435 ns | 0.35 pp |
| 64 rows, spread, cap 2 | 3,630 ns | 0.20 pp |

At r0 = 0.03 Ω the same kinds of configurations form the front (12.0 pp at
860 ns down to 0.5 pp at 11,630 ns). Fewer rows per read and a concurrency
cap both lower the peak current, and they trade latency differently.

**Noise.** At r0 = 0.001 Ω (a 0.005% drop) one chip still shows up to
±0.35 pp of "supply loss": at 32 rows per read 9 of 2,000 predictions change
(8 right → wrong, 1 wrong → right), because a tiny drop pushes borderline
values across an ADC rounding step. Averaged over three chips this is about
0. Single-chip differences below about 0.35 pp should not be read. Paired
standard errors vs sequential are 0.13–1.06 pp for digital offset and
0.07–0.19 pp for differential. The cap 2 and cap 4 numbers come from chip 0
only.

### What this means for Stage 1/2

- Digital offset is where the latency/accuracy trade-off exists in the
  sweep range (r0 = 0.001–0.03 Ω, kept as the grid for now). Differential
  and the unit column are free to run at maximum overlap in this range, so
  they serve as the contrast and the control.
- The knobs that move the trade-off are rows per read, the concurrency per
  slot (and per branch), placement over branches, and the bit-plane order.
  The fastest configuration for a given loss combines them, which is what
  Stage 1 (schedule) and Stage 2 (placement) are meant to search.
- Comparisons within about 0.5 pp need several chips or paired statistics.

Figures are produced by `scripts/option2_plots.py`.

## Mapper (plan Steps 5–7, design agreed 2026-11-15)

The mapper chooses, for one chip and one supply-loss budget, the row split,
the placement and the schedule with the lowest single-inference latency.

### Topology files (`topologies/*.json`, `reram_sim/topology.py`)

The user describes the chip as a JSON tree: the array size (one size per
chip), the read rail, and the supply wiring. Each entry of `supplies`
connects to the ideal source and shares no resistance with the others, so
separate entries are independent supplies. Inside an entry, arrays share
the resistance of their common path.

```json
{
  "v_read": 0.2,
  "array": {"rows": 128, "cols": 128},
  "supplies": [
    {"name": "trunk", "r": 0.01, "children": [
      {"name": "A", "r": 0.01, "chain": {"n": 4, "r_tap": 0.0025}},
      {"name": "B", "r": 0.01, "star":  {"n": 4, "r_leg": 0.0025}},
      {"name": "C", "r": 0.01, "children": [
        {"name": "c0", "r": 0.002, "array": true},
        {"name": "c1", "r": 0.004, "array": true}
      ]}
    ]},
    {"name": "D", "r": 0.02, "chain": {"n": 4, "r_tap": 0.0025}}
  ]
}
```

| Key | Meaning |
|---|---|
| `r` | ohms from the parent node |
| `"array": true` | an array draws its read current at this node |
| `chain` | `n` arrays tapped along one wire: the first at this node, each next one `r_tap` further |
| `star` | `n` arrays, each on its own leg `r_leg` from this node |

Arrays are numbered in the order they appear. Unknown keys, duplicate names,
negative resistances and nodes that mix `chain`/`star` with
`array`/`children` are rejected with the location of the problem.
`python scripts/show_topology.py <file> [--scale k]` prints the expanded tree
and the coupling matrix for checking. Every resistance can be multiplied by
a scale factor, so one file serves a whole resistance sweep.

| File | Wiring (resistances at r0 = 0.01 Ω) |
|---|---|
| `4x4.json` | shared trunk r0 → 4 branches r0, 4 arrays per branch with r0/4 between taps (same matrix as `branched_chain(4, 4, r0, r0, r0/4)`, test) |
| `2x8.json` | shared trunk → 2 branches of 8 arrays |
| `4x4_independent.json` | the 4x4 branches with no shared trunk: 4 independent supplies |
| `16_supplies.json` | every array on its own supply, feed r0 |

### Problem

minimize latency T(p, s) subject to
**supply loss = max over k ∈ {0, 1, 2} of A_ref,k − A_HW,k(p, s) ≤ budget**
on the search set (the first 5000 Fashion-MNIST test images), where A_ref,k
is the accuracy of the **unsplit** partition (128 rows per array, 128 rows
per read) on chip k with no supply drop. A row split that lowers the no-drop
accuracy is charged to the budget. The chosen mapping is then evaluated once
on the test set (the other 5000 images) on chips 0–2 and, unchanged, on
held-out chips 3 and 4, which the search never saw. In the main comparison
every block keeps 128 rows per array (rows per read is still searched);
splits across arrays are run as a separate variant.

**Why three chips (decided 2026-11-16).** A first sweep searched on chip 0
only (2000 search images; results kept in
`results/mapper/earlier/single_chip_margin/`). Its mappings met
the budget on chip 0's test set, but where serialization was needed (search
loss ≥ 0.4 pp, offset_digital) chip 1 exceeded the budget in 25% of runs and
chip 2 in 65%. The drop causes the same logit error on every chip (mean
|Δlogit| 0.83 / 0.83 / 0.81, 4x4, r0 = 0.01 Ω, max overlap). What differs is
how many images the drop happens to fix: chip 0's own programming errors
leave more images for the drop to undo (184 gained vs 117 and 112 out of
8000), so its net loss is smaller. A search on one chip exploits that chip's
errors. A fixed 0.25 pp search margin did not help (all-chip compliance 6% →
10%, +13% median latency), so it was dropped.

**Why 128 rows per array (decided 2026-11-16).** A mapping with 128 rows
per array, read in any number of rows at a time, uses the same programmed
cells as the reference. Its programming error cancels exactly in
A_ref,k − A_HW,k, and only the drop's effect is left. A 64-row layout is a
separate write with its own programming error, which the reference does not
share:
- **Noisier on the same chip.** Even with no drop, it classifies about 9% of
  the images differently from the reference (447 of the 5000 search images
  on chip 0, against 52 for 128 rows read 64 at a time). Its measured loss
  is the small difference of two large counts (221 lost, 226 gained), so its
  paired standard error is about 0.42 pp against 0.14 pp.
- **A new random draw on every chip.** Its no-drop loss against the
  reference ranges from −0.52 to +3.06 pp over chips 0–4 (test set; see
  "Split floor" in Results). Three search chips cannot predict a fourth.

In the second sweep, which allowed splits, all 6 across-array splits went
over budget on the held-out chips (4.45–5.98 pp at a 2 pp budget), against
0 of 104 mappings with 128 rows per array. The split variant of the current
run repeats this: all 4 of its splits fail (see Results). Other references
do not fix this. Against software accuracy, every loss includes the chip's
programming error, which is 2.10–2.40 pp on search chips 0–2 (2000 search
images) and above every budget. Against the split's own no-drop write,
chip 3 still loses 1.4–2.9 pp, while the other chips lose 0.2–1.6 pp.

**Noise (decided 2026-11-16: 5000 search images).** The supply loss counts
the images the drop flips relative to the reference. At a small drop only a
handful of borderline images decide it. Even a fully sequential schedule
flips images both ways (27 lost and 17 gained of 2000, 2x8, r0 = 0.01 Ω).
With 2000 search images the paired standard error near the budget was about
0.35 pp. That decided close calls. For example, take offset_unit, 4x4,
r0 = 0.001 Ω, budget 0.5 pp:
- full's climbed placement measured 0.55 pp at max overlap and 0.60 pp
  with the sequential schedule;
- the packed placement measured 0.35 pp;
- so full gave up on 128 rows per read and took 1655 ns, while
  serialize_only took 860 ns.

On 5000 images the three measure 0.20, 0.20 and 0.24 pp. On the test set
both placements lose 0.14 pp. The standard error scales as 1/√images: about
0.22 pp on 5000 search images, and about 0.23 pp on the 5000 test images
instead of 0.18 pp on 8000. Differences smaller than that are not
meaningful, and a mapping that truly sits at the budget can still be judged
either way.

### Decisions

| Decision | Options | Latency cost |
|---|---|---|
| Rows per array (one value per chip) | 128, 64, 32: a block's rows; fewer rows split each matmul across more arrays. Main comparison: 128 only; the split variant searches all three | about none (same slots; +35 ns of extra partial-sum adds at 64), but needs free arrays |
| Rows per read (one value per chip) | ≤ rows per array: rows enabled per read; fewer means more reads of the same array | +795 ns for 128 → 64 |
| Placement | block → array | none |
| Bit-plane order | aligned or staggered | none |
| Serialization | move one read out of a slot | +70 ns per new slot (part of the read overlaps the accumulator) |

**Splitting across arrays only helps when the extra arrays sit on otherwise
idle supply wires.** A read's drop is the sum, over every wire segment it
shares, of that segment's resistance × the current through it in that slot.
Two 64-row halves read in the same slot draw the same total current as one
128-row read, so if both halves still pass through the same trunk or branch
nothing changes. Splitting over time halves the current per slot. Estimate
with ideal arrays, chip 0, maximum overlap (weighted layer-0 drop / supply
loss):

| Topology | no split (8 arrays, 860 ns) | 64 rows per array (15 arrays, 895 ns) | 64 rows per read (8 arrays, 1655 ns) |
|---|---|---|---|
| 4x4 shared trunk, r0 = 0.01 Ω | 0.63% / 1.70 pp | 0.64% / 2.35 pp | 0.32% / 0.90 pp |
| 4x4 shared trunk, r0 = 0.03 Ω | 1.86% / 10.45 pp | 1.89% / 11.20 pp | 0.94% / 3.85 pp |
| 4 independent branches, r0 = 0.03 Ω | 0.43% / 1.45 pp | 0.47% / 1.60 pp | 0.22% / 0.55 pp |
| 16 independent supplies, r0 = 0.03 Ω | 0.28% / 0.85 pp | 0.14% / 0.40 pp | 0.14% / 0.20 pp |

### Search (`reram_sim/mapper.py`)

```
row candidates (rows per array, rows per read), rows per read <= rows per array,
  that fit the array count (main comparison: rows per array = 128); visited
  fastest max-overlap latency first
for each candidate (stop once its max-overlap latency >= best feasible found):
  0. packed placement (block i on array i), max-overlap schedule
  1. placement: hill-climb on the rail score (move a block to a free array or
     swap two blocks); simulate the climb's end point; then keep the better of
     aligned / staggered bit planes
  2. if over budget: if even the sequential schedule misses the budget, the
     candidate is infeasible; otherwise move reads one at a time:
       the read whose removal cuts the slot's rail score most ->
       the existing slot where it adds the least score, if that is still a net
       reduction; otherwise a new slot at the end of its layer
     simulate after every move, until the budget is met
  3. cleanup: for each added slot (newest first) put its reads back; keep the
     change if the budget still holds (one slot less)
return the fastest feasible mapping, or "infeasible"
```

**Rail score.** A fast proxy that ranks moves without running the accuracy
simulator. For read j in a slot, its nominal current I_j on the search
images (software layer inputs), its first-order drop
drop_j = Σ_k R[p_j, p_k] I_k / V_nom, and its shift-add weight
c_j = 2^plane / 15:

    score(slot) = Σ_j c_j · E[I_j · drop_j]

Under digital offset a read's error is about drop_j × its analog output
(offset included), and that output summed over columns is proportional to
I_j; the shift-add then multiplies it by c_j. So a read that draws little
current adds little error even where the drop is large (block 6 of layer 0,
16 rows, 0.7 mA), and an MSB-plane read counts 8× an LSB-plane read. A
read's removal benefit is the score between it and the rest of its slot in
both directions: the drop it suffers from them plus the drop it causes them.
Feasibility is always decided by the full simulator (0.28 s per evaluation
of 2000 images), never by the score.

**One simulated placement (decided 2026-11-16).** The second sweep simulated
the 8 best placements with distinct rail scores. They were near-copies of
the climb's end point: one block moved one tap along its branch, or two
similar blocks swapped. Their rail scores were within 0.015–0.13% of each
other, and they measured the same up to noise. On offset_digital, 4x4,
r0 = 0.03 Ω, the 8 measured 13.20–13.30 pp, against 17.35 pp for packed. So
the extra simulations only picked the luckiest measurement (full kept a copy
other than the first in 82 of 251 candidates). A rule that only skips
placements within 1% of each other would still simulate 8, at 1% … 8% worse
rail score, so full now simulates only the climb's end point (`top_k` = 1).
With `top_k` > 1, placements within 1% of one already kept are skipped
(`min_gap`).

**Pruning.** A read alone in a slot sees only its own drop, the least any
schedule can give it at that placement. If the sequential schedule misses
the budget, the candidate is skipped without serializing.

**Baselines** (packed placement, unsplit rows, same chips and search set):
`cap_sweep` is the fastest earliest-legal schedule with at most k reads per
slot that meets the budget (k = 8 … 1); `serialize_only` is steps 0, the
bit-plane order, 2 and 3, with no placement search or row split.

**Comparison grid** (`scripts/mapper_compare.py`, decided 2026-11-15/16): 3
encodings × 4 topologies × r0 ∈ {0.001, 0.003, 0.01, 0.03} Ω (plus 0.1 Ω for
`4x4_independent` and `16_supplies`, whose drop stays small over the common
grid) × budget ∈ {0.5, 1, 2} pp × 3 methods; search chips 0–2, held-out
chips 3–4; 5000 search and 5000 test images; 128 rows per array. The split
variant (`--array-split`) runs full alone on the same grid with rows per
array 128, 64 or 32, into `results/mapper/with_array_splits/`.

```bash
$PY scripts/show_topology.py topologies/4x4.json --scale 3   # check a topology file
$PY scripts/mapper_compare.py --enc offset_digital --topo 4x4 --r0 0.01 --budget 1 --log
# full comparison: build chips 0-4 once per encoding, then one process per
# encoding x topology (about 1.2 GB each), then merge
$PY scripts/mapper_compare.py --warm --enc offset_digital                                # ... x 3
$PY scripts/mapper_compare.py --enc offset_digital --topo 4x4 --tag offset_digital_4x4   # ... x 12
$PY scripts/mapper_compare.py --enc offset_digital --topo 4x4 --tag offset_digital_4x4 \
    --method full --array-split                                                          # ... x 12
$PY scripts/mapper_compare.py --merge offset_digital_4x4,offset_digital_2x8,...         # -> compare.csv, runs.jsonl
$PY scripts/mapper_compare.py --merge offset_digital_4x4,... --array-split              # the same for the variant
$PY scripts/mapper_plots.py                                  # figures + the tables in Results
```

`mapper_compare.py` writes `results/mapper/compare[_<tag>].csv` (one row per
encoding, topology, r0, budget and method) and `runs[_<tag>].jsonl` (the
chosen placement, schedule, row candidates and search log of every run).
Earlier runs are kept in `results/mapper/earlier/`: `single_chip_margin/`
(first sweep, search on chip 0) and `worst_of_3_2000img/` (second sweep:
worst of chips 0–2, 2000/8000 images, 8 simulated placements, splits
allowed).
Columns: `array_split` marks the variant, `n_search_images` and
`n_test_images` give the image split, `n_sim` counts mappings evaluated,
each on `chips_per_sim` chips;
`supply_loss_search_pp` is the worst search chip and
`supply_loss_search_chip{0,1,2}_pp` each one; `supply_loss_test_chip{0..4}_pp`
are the test-set losses, summarized by `test_worst_search_chips_pp`,
`test_worst_heldout_pp`, `meets_budget_test_search_chips` and
`meets_budget_test_heldout`. `split_floor_pp` is the supply loss of the
chosen row split with the supply resistance set to zero: the part of the loss
that the split itself costs. It can be negative, because smaller partial sums
are rounded more finely by the ADC.

### Results (`results/mapper/`, run 2026-11-16)

The main comparison has 486 runs: 3 encodings × 54 cases (topology, r0,
budget) × 3 methods. The split variant (`with_array_splits/`) adds 162 runs
of full alone, with splits across arrays allowed. Every decision uses the
worst of search chips 0–2 on the 5000 search images. Each chosen mapping is
then evaluated on the other 5000 images on chips 0–4; chips 3 and 4 were
never seen by the search. Figures and tables come from
`scripts/mapper_plots.py`, the split-floor table from
`scripts/mapper_split_floor.py`.

**Encodings.** The mapper only matters for digital offset.
- **Differential:** all 54 cases run at max overlap (860 ns) with every
  method. The largest test loss on any chip is 0.30 pp, because under this
  encoding a supply drop acts as a pure gain.
- **Unit column:** all 54 cases run at max overlap with every method. The
  largest test loss on any chip is 0.56 pp. In the second sweep, on 2000
  search images, 6 cases at budget 0.5 did not run at max overlap, and full
  was slower than serialize_only in 4 of them. That was noise (see Noise
  above).
- **Digital offset:** the rest of this section.

**Digital offset, latency** (ns, cap_sweep / serialize_only / full; — =
infeasible; full's (rows per array, rows per read) when it reads fewer than
128 rows at a time). Cases where every method runs at max overlap (860 ns)
are left out. `mapper_latency.png` shows the whole grid.

| Topology, r0 (Ω) | budget 0.5 pp | budget 1 pp | budget 2 pp |
|---|---|---|---|
| 4x4, 0.001 | 1240 / 860 / 860 | 860 for all | 860 for all |
| 4x4, 0.003 | 3230 / 1630 / 940 | 1230 / 860 / 860 | 860 for all |
| 4x4, 0.01 | — / — / 2330 (128,64) | 3230 / 2030 / 1730 | 3230 / 1230 / 1030 |
| 4x4, 0.03 | — / — / — | — / — / 4435 (128,32) | — / — / 2830 (128,64) |
| 2x8, 0.003 | 3230 / 1730 / 1230 | 1240 / 1030 / 860 | 860 for all |
| 2x8, 0.01 | — / — / 3030 (128,64) | — / — / 1730 | 3230 / 1630 / 1135 |
| 2x8, 0.03 | — / — / 7130 (128,32) | — / — / 4835 (128,32) | — / — / 3135 (128,64) |
| 4x4_independent, 0.01 | — / — / 1655 (128,64) | 2030 / 930 / 860 | 860 for all |
| 4x4_independent, 0.03 | — / — / 3255 (128,32) | — / — / 1655 (128,64) | 3230 / 1835 / 930 |
| 4x4_independent, 0.1 | — / — / — | — / — / 4035 (128,32) | — / — / 3255 (128,32) |
| 16_supplies, 0.01 | — / — / 1655 (128,64) | 860 for all | 860 for all |
| 16_supplies, 0.03 | — / — / 3255 (128,32) | — / — / 1655 (128,64) | 860 for all |
| 16_supplies, 0.1 | — / — / — | — / — / 3255 (128,32) | — / — / 3255 (128,32) |

- **Feasibility:** full finds a mapping in 51 of 54 cases, against 33 for
  each baseline. In 18 cases only full is feasible. Full is infeasible only
  at budget 0.5 on 4x4 at 0.03 Ω and on 4x4_independent and 16_supplies at
  0.1 Ω.
- **Speed:** where a baseline needs more than max overlap, full takes a
  median 0.77× the latency of serialize_only (range 0.51–0.92, n = 8) and
  0.40× that of cap_sweep (range 0.29–0.70, n = 10). Full is never slower
  than a baseline in any encoding.
- **Rows per read:** full reads all 128 rows at a time in 34 cases, 64 in 8
  and 32 in 9.
- **On 16 independent supplies** there is no coupling to serialize away:
  each array's drop comes only from its own feed. Only fewer rows per read
  helps.
- **Search effort:** full evaluates 15.6 mappings on average (maximum 177),
  each on 3 chips. That takes 54 s on average and at most 831 s per run. The
  second sweep, which simulated 8 placements per row setting on 2000 images,
  evaluated 34.5 on average (maximum 271).

**Budget on the test set.** Of 441 feasible runs (all methods and
encodings), 3 go over budget on a test-set chip. All 3 are at budget 0.5,
over by at most 0.08 pp, which is within the test-set noise of about
0.23 pp:
- full, digital offset, 2x8, 0.03 Ω: 0.58 pp on held-out chip 4;
- full, unit column, 4x4, 0.03 Ω: 0.54 pp on held-out chip 4;
- cap_sweep, unit column, 2x8, 0.03 Ω: 0.56 pp on search chip 2.

**Transfer to unseen chips** (`mapper_transfer.png`; digital offset, full,
the runs that need more than max overlap):

| Search | Images (search / test) | Rows per array | Unseen chips | Runs over budget on an unseen chip |
|---|---|---|---|---|
| chip 0 only (first sweep) | 2000 / 8000 | 128, 64, 32 | 1, 2 | 17 of 18 (94%) |
| worst of chips 0–2 (second sweep) | 2000 / 8000 | 128, 64, 32 | 3, 4 | 6 of 23 (26%), all 6 across-array splits |
| worst of chips 0–2, split variant | 5000 / 5000 | 128, 64, 32 | 3, 4 | 5 of 24 (21%): the 4 across-array splits and the 0.58 pp case above |
| **worst of chips 0–2, main** | 5000 / 5000 | 128 | 3, 4 | **1 of 24 (4%)**: the 0.58 pp case above |

**Splits across arrays** (the variant, `results/mapper/with_array_splits/`).
With splits allowed, full chooses (64,32) in 4 cases, all at budget 2 pp
and high resistance, and is faster there. Everywhere else it returns the
same mapping as the main run.

| Case | main, 128 rows per array (ns) | variant, (64,32) (ns) | variant test loss, chips 0 / 1 / 2 (pp) | chip 3 | chip 4 |
|---|---|---|---|---|---|
| 4x4, 0.03 Ω | 2830 | 2535 | 0.72 / 1.14 / 2.22 | **5.50** | 0.30 |
| 2x8, 0.03 Ω | 3135 | 3035 | 1.00 / 1.22 / 2.08 | **5.40** | 0.44 |
| 4x4_independent, 0.1 Ω | 3255 | 2240 | 0.82 / 1.14 / 2.46 | **5.58** | 0.48 |
| 16_supplies, 0.1 Ω | 3255 | 1690 | 0.04 / 0.50 / 2.04 | **4.34** | 0.08 |

All 4 miss the 2 pp budget on held-out chip 3, by 2.3–3.6 pp. They also
miss it on search chip 2's own test set, by 0.04–0.46 pp. On the search set
they measured 1.84–2.00 pp, and 1.56 pp of that is chip 2's split floor (no
drop). Measured against the split's own no-drop write instead, chip 3 still
loses 1.18–2.42 pp, while the other chips lose 0.16–1.42 pp.

**Split floor** (`split_floor_offset_digital.csv`; no-drop accuracy loss
against the unsplit reference, test set, 5000 images):

| Row setting | chip 0 | chip 1 | chip 2 | chip 3 | chip 4 |
|---|---|---|---|---|---|
| (64,64), across arrays | −0.52 | +0.08 | +1.72 | **+3.06** | −0.12 |
| (64,32), across arrays | −0.42 | +0.20 | +1.88 | **+3.16** | −0.42 |
| (128,64), over time | −0.28 | −0.08 | +0.18 | −0.10 | +0.10 |
| (128,32), over time | −0.34 | −0.24 | +0.00 | −0.04 | +0.00 |

- **Disagreement with the reference:** an across-array split classifies
  405–520 of the 5000 test images differently from the reference (8–10%).
  A split over time, which reads the reference's own cells, differs on 50–89
  (1–2%).
- **Spread across chips:** the across-array floor runs from −0.5 to
  +3.2 pp, wider than the budgets. The search accepts a split when chips
  0–2 happen to draw well enough.
- **Chip 3:** its unsplit draw is its best (A_ref 87.48%, the highest of the
  five), so any re-draw loses against it.

This is a property of the programming error, not of the supply drop. The
main comparison therefore keeps 128 rows per array.

**What the changes cost and bought** (full, digital offset, latency in ns):

| Case | search on chip 0 (first sweep) | worst of chips 0–2, 2000 images (second sweep) | worst of chips 0–2, 5000 images, 128 rows per array (main) |
|---|---|---|---|
| 4x4, 0.01 Ω, budget 1 | 1135 | 1830 | 1730 |
| 2x8, 0.01 Ω, budget 1 | 1230 | 2130 | 1730 |
| 4x4, 0.03 Ω, budget 1 | 3030 | 4830 | 4435 |
| 2x8, 0.03 Ω, budget 0.5 | 4230 | infeasible | 7130 |
| 16_supplies, 0.03 Ω, budget 1 | 860 | 1655 | 1655 |

- **Searching on three chips costs latency** (first vs second sweep). Part
  of that cost is real: chips 1 and 2 lose more to the same drop than
  chip 0 does. Part is noise: the maximum of three noisy estimates is biased
  upward.
- **5000 search images shrink the noise part.** Take the 42 cases where the
  second sweep chose 128 rows per array and both runs are feasible. The main
  run is faster in 11 and equal in 31, never slower; where it needed more
  than max overlap, the median ratio is 0.92. Three cases became feasible:
  2x8 at 0.03 Ω with budget 0.5, and 4x4_independent and 16_supplies at
  0.1 Ω with budget 1.
- **Some bias remains at almost no drop.** At r0 = 0.001 Ω the worst search
  chip shows 0.38 pp (4x4) and 0.40 pp (2x8), while the held-out chips lose
  at most 0.10 pp on the test set.
