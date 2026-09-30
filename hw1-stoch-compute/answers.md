# HW1: Stochastic Computing

## Part A

Implementation (`PosStochasticComputing`):
- `to_stoch(p, n)`: each of the n bits is 1 if a uniform random draw in [0,1) is < p, else 0 (Bernoulli(p) bits).
- `from_stoch(s)`: (# of 1s) / len(s).
- `stoch_add(a, b)`: MUX with a random 0.5-probability select line; each output bit comes from `a` or `b` with equal probability, so P(out=1) = (P(a)+P(b))/2 (scaled addition).
- `stoch_mul(a, b)`: bitwise AND; for independent streams, P(out=1) = P(a)·P(b).

Results for `1/2*(0.8*0.4 + 0.6)` (reference 0.46), 10,000 trials (`results/partA_output.txt`, histograms in `results/partA_len*.png`):

| length | mean | std |
|---|---|---|
| 10 | 0.4579 | 0.1570 |
| 100 | 0.4608 | 0.0498 |
| 1000 | 0.4601 | 0.0159 |

**Q1.** The mean stays at the reference value (≈0.46) at every length, because the estimator is unbiased: each output bit is an independent Bernoulli(0.46) bit, so E[result] = 0.46 regardless of L. The spread shrinks as the length grows. The output value is a binomial count divided by L, so Var = p(1−p)/L = 0.2484/L, i.e. std = 0.498/√L ≈ 0.157, 0.0498, 0.0157 for L = 10, 100, 1000, which matches the measurements. A 10× longer bitstream gives 10× smaller variance but only a √10 ≈ 3.16× smaller std.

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
