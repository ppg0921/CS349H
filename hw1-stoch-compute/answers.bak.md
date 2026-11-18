# HW1: Stochastic Computing

## Part A

Results for `1/2*(0.8*0.4 + 0.6)` (reference 0.46), 10,000 trials (`results/partA_output.txt`, histograms in `results/partA_len*.png`):

| length | mean | std |
|---|---|---|
| 10 | 0.4579 | 0.1570 |
| 100 | 0.4608 | 0.0498 |
| 1000 | 0.4601 | 0.0159 |

**Q1.** The mean stays at the reference value (~0.46) as the length increases. The varience decrease with 1/√L as L increases., because the estimator is unbiased: each output bit is an independent Bernoulli(0.46) bit, so E[result] = 0.46 regardless of L. The spread shrinks as the length grows. The output value is a binomial count divided by L, so Var = p(1−p)/L = 0.2484/L, i.e. std = 0.498/√L ≈ 0.157, 0.0498, 0.0157 for L = 10, 100, 1000, which matches the measurements. A 10× longer bitstream gives 10× smaller variance but only a √10 ≈ 3.16× smaller std.

**Q2.** The smallest nonzero value a 1000-bit stream can represent is 1/1000 = 0.001 (a single 1 among 1000 bits). Generating a stream for p = 0.001 does **not** reliably give that value (`results/partA_experiments_output.txt`). The number of 1s is Binomial(1000, 0.001) ≈ Poisson(1):
- only ≈36.8% of streams have exactly one 1 (value 0.001);
- ≈36.8% have no 1s at all (value 0);
- the rest are 0.002, 0.003, … (≈18%, 6%, 2%).

The mean over many streams converges to 0.001 (measured 0.001003), but the std (≈0.001) is as large as the value itself (100% relative error). So a single 1000-bit stream cannot represent 0.001 accurately. Near the resolution limit the result is dominated by quantization and sampling noise.

**Q3.** A length-L stream encodes V as (# of 1s)/L, so it can only represent multiples of 1/L. To represent V exactly, V·L must be an integer. If V = p/q in lowest terms, then

    L = k·q,  k = 1, 2, …   (minimum L = q)

For a V written with d decimal digits after the "0." (V = m/10^d), this gives L = 10^d in general (q divides 10^d):

    L = 10^d = 1 / (resolution of V)

L does **not** depend on the magnitude of V, only on its precision (number of digits). For example, V = 0.001 and V = 0.999 both need L = 1000 (1 one vs. 999 ones out of 1000), and V = 0.5 needs only L = 2. L grows **exponentially with the number of digits** of V: each extra decimal digit costs 10× more bits. (This is the same criterion as Part Y: a length is sufficient if L·t ≥ 1 for the smallest step t that has to be resolved, here t = 10^-d.)

As an integer, V needs L' bits to hold m = V·10^d ≤ 10^d. In the worst case (e.g. 0.999 → 999) this is

    L' = ⌈log₂(10^d)⌉ = ⌈d·log₂10⌉ ≈ 3.32·d

So L' grows **linearly with the number of digits** (logarithmically in 1/resolution), e.g. 10 bits for any 3-digit V vs. L = 1000 bits for the stochastic stream. Equivalently, L ≈ 2^L': the stochastic representation is exponentially less compact than binary.

Even with L = 10^d, a *randomly generated* stream only has the right number of 1s with some probability (Q2). The value is represented exactly only if the stream contains exactly V·L ones, which a deterministic/unary encoding guarantees but the Bernoulli generator does not.

**Q4.** Multiply four independently generated 0.1 bitstreams, all with n = 1000:

```python
a = to_stoch(0.1, 1000); b = to_stoch(0.1, 1000)
c = to_stoch(0.1, 1000); d = to_stoch(0.1, 1000)
res = stoch_mul(stoch_mul(a, b), stoch_mul(c, d))    # 0.1^4 = 1e-4
```

Every input is ≥ 0.1 and every constant is its own bitstream, but the true result is 1e-4 < 1/1000, the smallest value a 1000-bit stream can represent. The output can only be 0, 0.001, 0.002, … . In the experiment, 90.05% of trials returned exactly 0 (theory: (1−1e-4)^1000 ≈ 0.905), and the rest returned 0.001–0.003, i.e. ≥10× too large. The mean over trials is ≈1e-4 (9.4e-5 measured) but std = 3.1e-4, so no individual execution gives the correct answer (`results/partA_q4.png`).

## Part X

Implementation (`PosStochasticComputing`, enabled only by `APPLY_FLIPS` / `APPLY_SHIFTS`, which are `False` by default and only set to `True` in the Part X section of the script; per-bit probabilities `FLIP_PROB` / `SHIFT_PROB`, default 0.0001):
- `apply_bitflip`: a uniform random draw per bit index decides whether that index is an error (probability `FLIP_PROB`); erroneous bits are flipped (XOR 1), all others are unchanged.
- `apply_bitshift`: a uniform random draw per bit index decides whether a shift error occurs there (probability `SHIFT_PROB`, at most one shift per index). At each error index the bit is duplicated, the rest of the stream is delayed by one position, and the tail is truncated so the length is preserved (e.g. an error at index 1 turns `00101` into `00010`).
- Where they are applied: **bit flips** (storage / circuit errors) are applied to every bitstream that is produced: the output of `to_stoch` (stored value) and the outputs of `stoch_mul` and `stoch_add` (computation). **Bit shifts** (timing errors, one stream lagging the other) are applied to the second input of each two-input operation (`stoch_mul`, `stoch_add`) before the gate is evaluated.

Results, `1/2*(0.8*0.4 + 0.6)` (reference 0.46), 10,000 trials (`results/partX_experiments_output.txt`, histograms `results/partX_*.png`):

| error | per-bit prob | L=10 mean / std | L=100 mean / std | L=1000 mean / std | L=10000 mean / std |
|---|---|---|---|---|---|
| none (Part A) | – | 0.4579 / 0.1570 | 0.4608 / 0.0498 | 0.4601 / 0.0159 | – |
| flip | 0.0001 | 0.4608 / 0.1563 | 0.4604 / 0.0498 | 0.4601 / 0.0159 | 0.4600 / 0.0050 |
| flip | 0.1 | 0.4734 / 0.1580 | 0.4717 / 0.0505 | 0.4719 / 0.0158 | 0.4715 / 0.0050 |
| shift | 0.0001 | 0.4606 / 0.1591 | 0.4600 / 0.0496 | 0.4600 / 0.0159 | 0.4600 / 0.0050 |
| shift | 0.1 | 0.4575 / 0.1608 | 0.4604 / 0.0509 | 0.4599 / 0.0160 | 0.4599 / 0.0050 |

**Q1 (bit flips).** With a per-bit flip probability of 0.0001 the results are indistinguishable from the error-free computation (mean 0.4601, std 0.0159 at L=1000). Only ~0.1 bits per 1000-bit stream are flipped, far below the stochastic sampling noise (~16 ones). With a flip probability of 0.1 the computation becomes **biased**: the mean shifts to ≈0.4717 (+0.0117, ≈+2.5%) at every length, while the std stays essentially the same as the error-free case. A flip with probability e turns a stream of value p into one of value p(1−e) + (1−p)e = p + e(1−2p), i.e. it pulls every value toward 0.5. Propagating this through the computation (flips on w, x, y, the product and the sum) predicts 0.4715, which matches the measurement. The bias here is relatively small only because the intermediate values are near 0.5; values near 0 or 1 would be affected much more (e.g. 0.01 → 0.108 for e = 0.1).

**Q2 (bit shifts).** With a per-bit shift probability of 0.0001 there is no observable effect (mean 0.4600, std 0.0159 at L=1000). With a shift probability of 0.1 (~100 shifts per 1000-bit stream) the mean is **still unbiased** (0.4599 at L=1000), and the std grows only slightly (0.0160 vs. 0.0158 at L=1000; 0.0050 vs. 0.0050 at L=10000). Shift errors do not change the value of a stream: a duplicated bit is still a Bernoulli(p) sample, and dropping the tail bits removes Bernoulli(p) samples, so the fraction of 1s is still p in expectation. Because the input streams are generated independently, delaying one of them relative to the other keeps them independent, so AND still computes a·b and the MUX still computes (a+b)/2. The only cost is that duplicated bits are no longer independent samples, which slightly reduces the effective number of samples and so slightly raises the variance. (Shifts would matter if the computation depended on the alignment of correlated streams, e.g. when the same stream is reused as in Part Z; there a shift would actually decorrelate the copies.)

**Q3 (summary).** The computation is robust to these non-idealities. At low error rates (0.0001) neither kind of error has a measurable effect. At a high error rate (0.1), shift errors still leave the result unbiased with only a marginal variance increase, while flip errors introduce a systematic bias toward 0.5 (+0.0117 here). No single erroneous bit is catastrophic, since every bit has the same weight 1/L (unlike binary, where flipping the MSB changes the value by 0.5). As the bitstream length grows, the variance keeps shrinking as 1/L in all cases (std ≈ 0.16 → 0.05 → 0.016 → 0.005), but the flip-induced bias does **not** shrink: it stays ≈ +0.0115 at every length because it is a property of the per-bit error rate, not of the sampling. For short streams (L ≤ 100) the bias is hidden by sampling noise (std 0.05–0.16 ≫ 0.0117). For long streams (L = 10000, std 0.005) it dominates the error, and the distribution visibly no longer centers on the reference value. Longer bitstreams reduce random error but cannot remove systematic error caused by bit flips.

## Part Y

**Q1.** The analysis tracks, for every value in the expression, its *precision*, i.e. the smallest nonzero value it can take, and keeps one running variable `size`, the largest bitstream length required so far (initially 1). Following the definition in the handout, a length N is sufficient for a value with precision t iff N·t ≥ 1, so the length required by a value is `req_length(t) = ⌈1/t⌉`. Precisions are propagated bottom-up through the expression, one rule per operation:

- `stoch_var(prec)`: an input variable; its precision is `prec`.
- `stoch_mul(p1, p2)`: the smallest product of two values is the product of their smallest values, so the result precision is `p1·p2`. Multiplication makes values smaller, so this is where the length requirement grows.
- `stoch_add(p1, p2)`: our addition is scaled, ½(a+b), so the smallest result is `½(p1+p2)`. This is always ≥ min(p1, p2), so a scaled addition never requires a longer bitstream than its operands already did.

After computing each result precision (including the input variables), the analyzer updates `size = max(size, ⌈1/t⌉)`. `get_size()` returns this maximum: the bitstream must be long enough for *every* intermediate value, so the final size is determined by the value with the smallest precision anywhere in the computation, not only by the final result. (Sanity check: the handout example `(x+y)+z` with precisions 0.01/0.02/0.03 gives 100.)

**Q2.** For `1/2*(w*x + b)` with prec(w) = 0.01, prec(x) = 0.1, prec(b) = 0.1:

| value | precision | required length |
|---|---|---|
| w | 0.01 | 100 |
| x | 0.1 | 10 |
| b | 0.1 | 10 |
| w·x | 0.01 · 0.1 = 0.001 | 1000 |
| ½(w·x + b) | ½(0.001 + 0.1) = 0.0505 | 20 |

The analysis returns a bitstream length of **N = 1000**, set by the product w·x.

**Q3.** With N = 1000, all 10 random executions were accurate on average: every mean was within 0.0003 of the reference (e.g. ref 0.3470 → mean 0.3470; ref 0.0745 → mean 0.0745), and every value in the computation was representable (none collapsed to 0). Individual runs, however, have std ≈ 0.008–0.016 (= √(p(1−p)/1000), as in Part A), i.e. a single execution is only accurate to about ±0.015, much coarser than the 0.001 precision the analysis guarantees. Also, some results are not exactly representable at N = 1000 (e.g. w=0.49, x=0.1, b=0.1 → 0.0745 would need 2000 bits), since the "sufficient" criterion N·t ≥ 1 ensures that the smallest value is representable, not exact representation or low sampling error (`results/partY_experiments_output.txt`, `results/partY_run*.png`).

## Part Z

Results for `1/2*(x*x + x)`, N = 1000, 10,000 trials, mean / std (`results/partZ_experiments_output.txt`, histograms `results/partZ_*.png`):

| x | ref | independent (`save_rngs=False`) | reused (`save_rngs=True`) | delayed, (N+1) bits (Q2) |
|---|---|---|---|---|
| 0.1 | 0.055 | 0.0550 / 0.0072 | 0.0999 / 0.0095 | 0.0551 / 0.0076 |
| 0.3 | 0.195 | 0.1948 / 0.0126 | 0.3001 / 0.0144 | 0.1949 / 0.0141 |
| 0.5 | 0.375 | 0.3750 / 0.0151 | 0.5000 / 0.0156 | 0.3750 / 0.0182 |
| 0.7 | 0.595 | 0.5950 / 0.0154 | 0.7000 / 0.0144 | 0.5949 / 0.0188 |
| 0.9 | 0.855 | 0.8550 / 0.0111 | 0.8999 / 0.0095 | 0.8549 / 0.0140 |

**Q1.** Yes, accuracy degrades badly. With `save_rngs` enabled the result is always ≈ x instead of ½(x²+x) (e.g. x = 0.5: 0.500 vs. ref 0.375). AND only computes a·b when its inputs are independent. Reusing the same bitstream makes the two inputs perfectly correlated, so `x AND x = x` and the multiplication is lost. The MUX then averages x with x, giving x. The error ½(x − x²) is systematic (a bias, not noise), so a longer bitstream does not reduce it.

**Q2.** Generate one (N+1)-bit stream s for x (k = 1) and multiply it by a 1-bit-delayed copy of itself:

    x          = s[0 : N]
    x_delayed  = s[1 : N+1]
    result     = stoch_add(stoch_mul(x, x_delayed), x)     # 1/2*(x*x + x)

Each product bit is s[i] AND s[i+1], two independently generated bits, so P(1) = x². In hardware this is a single D flip-flop delaying x by one clock cycle; the extra bit is just one more cycle of the same generator. The experiment confirms it is unbiased for all x (e.g. x = 0.5: 0.3750). The cost is one extra cycle and slightly higher variance (std 0.018 vs. 0.015 at x = 0.5), because adjacent product bits share a bit and the product is correlated with the x fed into the MUX. The method relies on consecutive bits being independent; for structured streams (e.g. deterministic/low-discrepancy SC) a larger delay k or a permutation of the stream would be needed.

## Part W: Stochastic-Computing Edge Detection

**Task.** We implement Roberts-cross edge detection with stochastic computing:

    G(i,j) = 1/2 * ( |I(i,j) − I(i+1,j+1)| + |I(i+1,j) − I(i,j+1)| )

Following prior work (Alaghi & Hayes, "Exploiting Correlation in Stochastic Circuit Design", ICCD 2013), all pixels are encoded with the **same** number sequence r (bitᵢ = 1 iff rᵢ < pixel), which makes the streams maximally correlated. Then a single XOR gate computes |a − b|: if a ≥ b, a's 1s are a superset of b's, and XOR is 1 exactly when rᵢ ∈ [b, a), i.e. with probability a − b. The two differences are combined with the usual MUX (scaled addition). We also compare random numbers against van der Corput (vdC), a low-discrepancy sequence (Najafi et al., ICCAD 2018). vdC fills [0,1] evenly (for L = 2^k, exactly one number per 1/L slot), so interval counts, and therefore |a − b|, are accurate to ~1/L instead of ~1/√L.

**Implementation.** `partW_edge_detection.py` (vectorized over all pixels; 128×128 synthetic test image with flat shapes, a gradient, and a soft blob; any image can be passed with `--image`). Bit flips and bit shifts reuse the Part X error model. Outputs and figures are in `results/partW/`.

**E1: Is correlation needed?** (L = 256, `E1_correlation.png`) Yes. With a shared sequence the edge map matches the reference (RMSE 0.0066). With independent random numbers per pixel, XOR computes a + b − 2ab instead of |a − b| (RMSE 0.42). Flat regions (a = b = v) then show 2v(1 − v) instead of 0, so the output is a shaded copy of the image rather than its edges. The measured output matches the a + b − 2ab prediction to within sampling noise (RMSE 0.03).

**E2: How do the number sequence and MUX select affect accuracy?** (RMSE vs. reference, mean of 5 runs, `E2_rmse_vs_length.png`, `E2_edge_maps_vs_length.png`)

| pixel sequence, MUX select | L=16 | L=256 | L=2048 | log-log slope |
|---|---|---|---|---|
| random, random | 0.0259 | 0.0052 | 0.0019 | −0.52 |
| vdC, random | 0.0135 | 0.0023 | 0.0008 | −0.60 |
| vdC, vdC base 3 | 0.0123 | 0.0009 | 0.0002 | −0.90 |
| vdC, same vdC sequence | 0.0163 | 0.0098 | 0.0097 | −0.10 |

Random streams converge as 1/√L. vdC improves accuracy, but the full ~1/L convergence needs the MUX select to come from a **separate** low-discrepancy sequence (vdC in base 3; together with base 2 this forms a 2-D Halton sequence). A random select reintroduces 1/√L noise. Reusing the pixels' sequence makes the select correlated with the data (select = 1 only when r < 0.5), which biases the sum: the error plateaus at ≈0.0097 regardless of L. So correlation must be *shared* where an operation needs it (XOR) and *avoided* where independence is needed (MUX select). We also observed that at short L the shared sequence gives spatially coherent artifacts (contour lines in smooth gradients) rather than random grain, since neighboring pixels with similar values get the same error.

**E3: How do hardware errors affect the result?** (L = 256, vdC + base-3 select, PSNR in dB, `E3_psnr_vs_error_rate.png`, `E3_edge_maps_with_errors.png`). "Storage" flips affect only the stored pixel streams, which is directly comparable to 8-bit binary with flips in its stored pixel bits. "All" additionally flips the XOR and MUX outputs, like the Part X model.

| per-bit error prob. | 1e-4 | 1e-3 | 1e-2 | 1e-1 |
|---|---|---|---|---|
| 8-bit binary, bit flips | 43.3 | 34.4 | 24.9 | 13.8 |
| SC, bit flips (storage) | 57.9 | 49.1 | 33.4 | 14.9 |
| SC, bit flips (all) | 56.0 | 45.0 | 28.0 | 10.7 |
| SC, bit shifts | 26.7 | 16.5 | 9.1 | 7.5 |

Under bit flips SC degrades more gracefully than binary (≈9–15 dB better for p ≤ 1e-2): each SC bit has weight 1/L, so flips appear as a faint uniform haze, while a flip in a high-order binary bit produces bright salt-and-pepper speckles. Bit shifts, however, are far more damaging than flips for this correlated design (26.7 dB already at p = 1e-4). A shift misaligns the rest of the stream, so the paired bits no longer share the same rᵢ and XOR drifts toward a + b − 2ab. This is the opposite of Part X, where shifts were harmless because the streams were independent: circuits that exploit correlation become sensitive to timing errors.

**Summary.** Correlated XOR gives a one-gate edge detector. Low-discrepancy sequences cut the required bitstream length substantially (at L = 256, 5.8× lower RMSE than random), provided each operation that needs independence gets its own sequence. The design is robust to bit flips but fragile to bit shifts.

### Part W (cont.): Detecting and Restoring Bit-Shift Errors

E3 showed that bit shifts break the correlated edge detector. We designed a circuit that detects a shift and undoes it (`partW_shift_restore.py`), and compared it with prior work (`partW_lee_sync.py`).

**Detection.** Two streams encoded from the same sequence r are *nested*: if a ≥ b, every 1 of b is also a 1 of a, so the pattern (aᵢ, bᵢ) = (0, 1) never occurs (and symmetrically if b > a). When the streams are aligned, one of the two disagreement counts c₁₀ = #(a=1, b=0) and c₀₁ = #(a=0, b=1) is therefore exactly 0. After a shift, aᵢ is paired with bᵢ₋₁, which comes from a different rᵢ, so both patterns appear. The detector keeps c₁₀ and c₀₁ over a sliding window of the last W = 32 cycles and triggers when min(c₁₀, c₀₁) ≥ θ = 3. Requiring several violations within the window makes the alarm need a sustained drop in correlation, not a single disagreement.

**Restoration.** The circuit keeps the last H = 16 raw bits of each XOR input in a short shift register. On a trigger it compares three alignments over this history: current, delay a by one more cycle, or delay b by one more cycle. It switches to the one with the fewest violations (keeping the current one on ties) and then resets the window. This determines which stream lagged. It also separates shifts from flips: a flip creates isolated violations under *every* alignment, so the current alignment wins and nothing changes, while a shift creates violations only under the wrong alignment.

**Results** (`results/partW/shift_restore/`):
- *Stream pairs* (4000 random (a, b), L = 1024, vdC, one injected shift): XOR error drops from 0.142 to 0.011. 66% of pairs are realigned, with a median latency of 15 cycles after the shift (90th percentile 30). The missed pairs are mostly ones with a value near 0 or 1, where violations are rare and the shift barely matters (their unfixed error is 0.019). With flips only, at p ≤ 0.01, ≤ 2.5% of pairs are ever realigned and the error is unchanged. At p = 0.05 the flips trigger the detector often and it sometimes picks the wrong alignment (error 0.048 → 0.053).
- *Edge detection* (L = 256, PSNR in dB):

| errors | shift 1e-4 | shift 1e-3 | shift 1e-2 | flip 1e-2 | shift 1e-3 + flip 1e-2 | shift 1e-2 + flip 1e-2 |
|---|---|---|---|---|---|---|
| no fix | 26.8 | 16.6 | 9.0 | 28.0 | 16.1 | 8.9 |
| our detector | 46.8 | 35.5 | 19.8 | 27.9 | 26.0 | 17.8 |

The detector recovers ~20 dB under shifts. Under flips alone it never interferes. With both errors combined it removes the shift damage and leaves the flip damage alone. It does not reach the error-free 61.3 dB: output bits produced between a slip and its detection stay wrong.

**Comparison with prior work.** Lee, Alaghi & Ceze ("Correlation Manipulating Circuits for Stochastic Computing", DATE 2018) proposed a *synchronizer*: a 3-state FSM (save depth D = 1) that passes equal bit pairs, saves an unpaired 1 (emitting 0, 0), and releases it as (1, 1) when the other stream's unpaired 1 arrives. It restores positive correlation without detecting anything. Our reimplementation reproduces their Table II (N = 256, all input values): output SCC 0.984 / 0.913 vs. their 0.996 / 0.903 for VDC/Halton and LFSR/VDC inputs, with the same small negative bias from "stuck" saved bits. On our edge detector, with identical injected errors:

| errors | none | shift 1e-3 | shift 1e-2 | shift 3e-2 | flip 1e-2 | shift 1e-2 + flip 1e-2 |
|---|---|---|---|---|---|---|
| no fix | 61.3 | 16.7 | 9.0 | 7.9 | 27.9 | 8.8 |
| synchronizer D = 1 | 50.9 | **50.9** | **49.0** | 43.2 | 31.8 | 30.4 |
| synchronizer D = 4 | 46.9 | 46.8 | 46.4 | **45.7** | **33.9** | **33.6** |
| our detector | **61.3** | 35.5 | 19.8 | 12.6 | 27.9 | 17.7 |

The synchronizer restores shifts much better than our detector. It acts on every cycle with no detection latency, it does not depend on the shift rate, and it also reduces flip errors by pairing away the unpaired bits that flips create. It is also far cheaper in hardware (2 flip-flops vs. two 32-bit windows, two 16-bit histories, and delay-line taps). Our detector's advantages are that it costs nothing on error-free streams (61.3 dB vs. 50.9 / 46.9 dB) and that it reports when a shift occurred. On aligned nested streams every unpaired bit has the same sign, so the synchronizer saves one and never releases it, which costs ≈ D/L per edge pixel. A natural combination would use our detector only to switch a synchronizer on when violations appear.
