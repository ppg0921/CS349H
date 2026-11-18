# HW1: Stochastic Computing

## AI disclosure
For part A, X, Y, and Z, I told AI how to implement the code, and then it implement the python for me. I also ask AI to layout the result table of each session for me in answer.md.
For part W, I first discuss with AI what topic to do first, and what the related works did. Then, I think of what to add on top of the current method. After that, I tell AI my thought about what to do and how to implement, and then ask AI to implement the python code for me. For the comparison session, I ask AI to reproduce the implementation for error correction in [3]. I also use AI to help insert images for me in the md file.

## Part A

Results for `1/2*(0.8*0.4 + 0.6)` (reference 0.46), 10,000 trials:

| length | mean | std |
|---|---|---|
| 10 | 0.4579 | 0.1570 |
| 100 | 0.4608 | 0.0498 |
| 1000 | 0.4601 | 0.0159 |

**Q1.** The mean stays near the reference value (~0.46) as the length increases. The varience decrease with $\frac{1}{L}$ as L increases.Idealy Var = p(1−p)/L.

**Q2.** 1/1000 (a 1 in 1000 bits). When I generate with probability 0.001, the mean converges to ~0.001, but the std is also ~0.001 (big std to mean ratio).

**Q3.** If V = p/q in lowest terms, then a length-L bitstream should be able to represent 1/q. So min L = q. L does not scale with V, and instead it scales with q. 

Assume V = p/q = n/10^d (here d is the smallest positive integer to represent V correctly), then L' = $\lceil log_2 (10^d)\rceil$ = $\lceil d \times log_2 (10)\rceil$. L' scales about linearly with d.

**Q4.** Multiply four independently generated 0.1 bitstreams, then the final result should be 0.0001 (<1/1000). 

Stochastic operations:
```python
a = to_stoch(0.1, 1000); b = to_stoch(0.1, 1000)
c = to_stoch(0.1, 1000); d = to_stoch(0.1, 1000)
res = stoch_mul(stoch_mul(a, b), stoch_mul(c, d))
```


## Part X

Results, `1/2*(0.8*0.4 + 0.6)` (reference 0.46), 10,000 trials:

| error | per-bit prob | L=10 mean / std | L=100 mean / std | L=1000 mean / std | L=10000 mean / std |
|---|---|---|---|---|---|
| none (Part A) | – | 0.4579 / 0.1570 | 0.4608 / 0.0498 | 0.4601 / 0.0159 | – |
| flip | 0.0001 | 0.4608 / 0.1563 | 0.4604 / 0.0498 | 0.4601 / 0.0159 | 0.4600 / 0.0050 |
| flip | 0.1 | 0.4734 / 0.1580 | 0.4717 / 0.0505 | 0.4719 / 0.0158 | 0.4715 / 0.0050 |
| shift | 0.0001 | 0.4606 / 0.1591 | 0.4600 / 0.0496 | 0.4600 / 0.0159 | 0.4600 / 0.0050 |
| shift | 0.1 | 0.4575 / 0.1608 | 0.4604 / 0.0509 | 0.4599 / 0.0160 | 0.4599 / 0.0050 |

**Q1.** Error rate 0.0001: the results are almost the same from the error-free computation. Error rate 0.1: the mean shifts to 0.4717 (+0.0117, ~+2.5%) at every length, while the std stays essentially the same as the error-free case. 

**Q2.** Error rate 0.0001: almost no effect. Error rate 0.1: the mean is still almost unbiased, and the std grows only slightly (but this increase gradually disappear with L increases).

**Q3.** Yes the computation is affected by non-idealities when the error rate is high (0.1), but not very serious. Bit flip increases the mean in this case (it gradually pulls the mean to near 0.5), and this effect does not vanish as L grows. For bit shift, it increases the std, but the std increase vanishes as L grows.

## Part Y

**Q1.** The length required by a value is $\lceil 1/{prec} \rceil$. The analysis tracks the precision for every value in the expression and keeps one internal variable `size`, representing the largest bitstream length required so far (initially 1). The value updates when the following functions are called.

- `stoch_var(prec)`: an input variable; its precision is `prec`.
- `stoch_mul(p1, p2)`: the smallest product of two values is the product of their smallest values, so the result precision is $p_1p_2$.
- `stoch_add(p1, p2)`: the smallest result possible is $\frac{1}{2}(p_1+p_2)$. This is always bigger than min(p1, p2), so an update is not required.

After computing each result precision (including the input variables), the analyzer updates the size so that it can accomadate the required precision . `get_size()` returns this size.

**Q2.** 1000.

**Q3.** With N = 1000, all 10 random executions were accurate on average and was within 0.0003 of the reference. However, the std is about 0.008-0.016 for the executions. Also, some results are not exactly representable at N = 1000 (e.g. w=0.49, x=0.1, b=0.1 --> 0.0745 would need 2000 bits).

{'x': 0.2, 'w': 0.97, 'b': 0.5}
ref=0.347000, mean=0.346976, std=0.014982

{'x': 0.3, 'w': 0.33, 'b': 0.1}
ref=0.099500, mean=0.099433, std=0.009412

{'x': 0.1, 'w': 0.78, 'b': 0.5}
ref=0.289000, mean=0.289147, std=0.014388

{'x': 0.7, 'w': 0.12, 'b': 0.6}
ref=0.342000, mean=0.341711, std=0.015011

{'x': 0.7, 'w': 0.29, 'b': 0.3}
ref=0.251500, mean=0.251515, std=0.013711

{'x': 0.3, 'w': 0.51, 'b': 0.9}
ref=0.526500, mean=0.526502, std=0.015749

{'x': 0.4, 'w': 0.22, 'b': 0.6}
ref=0.344000, mean=0.344030, std=0.015088

{'x': 0.7, 'w': 0.74, 'b': 1.0}
ref=0.759000, mean=0.758896, std=0.013440

{'x': 0.5, 'w': 0.75, 'b': 0.7}
ref=0.537500, mean=0.537365, std=0.015853

{'x': 0.1, 'w': 0.49, 'b': 0.1}
ref=0.074500, mean=0.074517, std=0.008298

## Part Z

Results for `1/2*(x*x + x)`, N = 1000, 10,000 trials

| x | ref | independent (mean/std) (`save_rngs=False`) | reused (mean/std)(`save_rngs=True`) | delayed, (N+1) bits (Q2) |
|---|---|---|---|---|
| 0.1 | 0.055 | 0.0550 / 0.0072 | 0.0999 / 0.0095 | 0.0551 / 0.0076 |
| 0.3 | 0.195 | 0.1948 / 0.0126 | 0.3001 / 0.0144 | 0.1949 / 0.0141 |
| 0.5 | 0.375 | 0.3750 / 0.0151 | 0.5000 / 0.0156 | 0.3750 / 0.0182 |
| 0.7 | 0.595 | 0.5950 / 0.0154 | 0.7000 / 0.0144 | 0.5949 / 0.0188 |
| 0.9 | 0.855 | 0.8550 / 0.0111 | 0.8999 / 0.0095 | 0.8549 / 0.0140 |

**Q1.** Yes, accuracy degrades badly. The result is always x since x AND x = x and thus incorrect. The MUX then averages x with x, giving x (it is MUXing the 2 same strings).

**Q2.** First generate a (N+2) bit bitstrem s, and then take the first N bits as $x$, the middle N bits as $x_{delayed1}$, and the last N bits as $x_{delayed2}$

    result = stoch_add(stoch_mul(x, x_delayed1), x_delayed2)

With this method, the bit-wise dependencies are eliminated (they are shifted by 1 and 2) so that the AND and MUX can still function healthily.

Here we only delay each variable by one bit, but it can be extended to more bits.

## Part W: Stochastic-Computing Edge Detection

**Task.** We implement Roberts-cross edge detection with stochastic computing:

    G(i,j) = 1/2 * (|I(i,j) − I(i+1,j+1)| + |I(i+1,j) − I(i,j+1)|)

following prior work [1]. We also compare random numbers against van der Corput (vdC), a low-discrepancy sequence [2]. Bit-flip and bit-shift error (from part X) are then applied and the effect of error is evaluated. Then, we came up with an error detection and correction method targeting bit shift error.

**Implementation.**  
#### Roberts-cross edge detection:

All pixels are encoded with the number sequence r ($bit_i = 1\  iff\  r_i < pixel \ value$). Then a single XOR gate is applied to two pixels with values a and b to compute |a − b|. The two differences are combined with the usual MUX (scaled addition) to obtain G(i, j).

I also compare different methods for bitstream generation. The first one is by conventional random numbers, and the second one is using van der Corput (vdC), a low-discrepancy sequence [2] that fills [0,1] evenly.

#### Error injection
We apply the error injection method in part X to the stored image steams and the gate outputs. Here, we consider the case where either bit-flip or bit-shift occurs and the case where both of them occur.

#### Error detection

Since Two streams are encoded from the same sequence r, if a >= b, every 1 of b is also a 1 of a, so the pattern ($a_i$, $b_i$) = (0, 1) never occurs (and vice versa if b > a). We define $c_{10}$ = #(a=1, b=0) and $c_{01}$ = #(a=0, b=1). When the streams are aligned, $c_{10}$ or $c_{01}$ should therefore be 0. After a shift, $a_i$ is paired with $b_{i-1}$, which comes from a different random number, so both patterns appear. The detector keeps $c_{10}$ and $c_{01}$ over a sliding window of the last W = 32 cycles and triggers when min($c_{10}$, $c_{01}$) = 3. 

#### Error Restoration
The mechanism will keep the last 16 raw bits of the XOR inputs. When the error detection scheme is triggered, it will compares three alignments over this history, which are current, delay a by one more cycle, or delay b by one more cycle. It chooses the one with the fewest violations (keeping the current one on ties) and then reset the window. This is for distinguishing between flip and shift errors.

**Results.**

All experiments below use a 128×128 synthetic test image, and the floating-point Roberts cross is used as ground truth. Code: `partW_edge_detection.py`, `partW_shift_restore.py`, `partW_lee_sync.py`.

We first check if our SC implementation for edge detection work and check if generating the bit streams with independent random numbers are feasible. The result is shown in Fig. 1.

<img src="https://lh3.googleusercontent.com/d/1svoOQs-avYJXAWCOT4u23XMFVeL0tFJ3" width="800">

*Fig. 1. Roberts-cross edge detection (L = 256). From left: input image, floating-point reference, SC with shared random sequence, SC with independent random numbers per pixel (shown on the full 0-1 scale).*

With the intended bitstream generation method (third panel), the SC edge map matches the reference (RMSE 0.0066). With independent random numbers per pixel (fourth panel), XOR computes a + b − 2ab so the output becomes a shaded copy of the input image.

We then compare the result between different sequence (and the MUX selection) generation methods.

<img src="https://lh3.googleusercontent.com/d/1ZZlkYsIF9ZbPUAakxnXh6olI_DTVQuxF" width="600">

*Fig. 2. RMSE of the SC edge map vs. bitstream length L for different pixel sequences and MUX select streams*

Random streams converge as $\frac{1}{\sqrt{L}}$ (slope ~-0.5). vdC pixel streams with a base-3 vdC select converge close to 1/L (slope −0.90), giving 5.8× lower RMSE than random at L = 256. The $\frac{1}{\sqrt{L}} noise comes back with a random select, and reusing the pixels' vdC sequence as the select makes it correlated with the data, so the error stops decreasing at ~0.0097.

Using the vdC design, the program inject bit flips and bit shifts (Part X model) and compare with an 8-bit binary implementation with flips in its stored pixel bits.

<img src="https://lh3.googleusercontent.com/d/1KJijgBMyI58ireyHQ1lql0ZwsucQ92ED" width="600">

*Fig. 3. PSNR of the edge map vs per-bit error probability for SC and 8-bit binary.*

<img src="https://lh3.googleusercontent.com/d/1tzKVM0iYE0NuxnSmkDNIHe4X1oRn-ZG3" width="600">

*Fig. 4. Edge maps under bit flips (8-bit binary and SC) and bit shifts (SC) at p = 0.001, 0.01, and 0.1.*

Under bit flips, SC stays 9~15 dB above binary storage for p <= 0.01, while binary flips in high-order bits produce bright speckles. For bit shift, the effects are far more damaging because a shift misaligns the XOR inputs, and thus XOR does not give correct |a-b| result.

Since shifts cause the main degradation, we apply the detector described in the implementation session above. We first test it on single stream pairs and then to the edge detector.

<img src="https://lh3.googleusercontent.com/d/1qUfIb54klj_0Qih0smkkGkwUyPql1tcq" width="600">

*Fig. 5. Violation count min(c₁₀, c₀₁) over a 32-cycle window for one stream pair (a = 0.7, b = 0.3, vdC) with a shift injected at t = 300, with and without the detector.*

We first tested for a pair with a = 0.7, b = 0.3, the violation count is 0 in the beginning and rises right after the injected shift. The detector realigns 17 cycles later, after which the violations disappear. Tested on 4000 random pairs, the XOR error drops from 0.142 to 0.011. The missed pairs mostly have values near 0 or 1, where the shift barely changes the result.

On the edge detector, the realignment recovers clean edges at p = 0.001 and ~20 dB of PSNR in general. In Fig. 7, with flips only the detector leaves the edge map unchanged, and with both errors it brings the buried edges back while the flip haze remains. It does not reach the error-free case because the bits produced before a shift is detected stay wrong, and at a high flip rate the frequent violations cause wrong realignments.

<img src="https://lh3.googleusercontent.com/d/1LUGm2dJRf7MOpnbT2Zi1vR585LNkQgFv" width="600">

*Fig. 6. Edge maps under shift errors (p = 0.001, 0.01, 0.03) without correction (top) and with the detector (bottom).*

<img src="https://lh3.googleusercontent.com/d/1IxRcme-Pw0ySsoqONCLrEP_VvvrxWp2q" width="450">

*Fig. 7. Edge maps with bit flips only (p = 0.01, top) and with both shift and flip errors (p = 0.01 each, bottom), without correction (left) and with the detector (right).*


##### Comparison with prior work

We compare with the synchronizer of Lee et al. [3], a 3-state FSM that saves an unpaired 1 and releases it when the other stream's unpaired 1 arrives, restoring correlation without detection. Our reimplementation reproduces their Table II.

<img src="https://lh3.googleusercontent.com/d/15fOAeEp1zg7qaY8hriL3UMEvfqhX1xt8" width="600">

*Fig. 8. PSNR vs. per-bit shift probability for no correction, the Lee et al. synchronizer [3] (D = 1, 4), and our detector (L = 256, identical injected errors).*

The PSNR of synchronizer in [3] stays at 43-51 dB even with increased error rate, while our detector drops from 47 to 13 dB as shift error increases. The synchronizer in [3] also reduces flip errors and is much cheaper in hardware. As shown in Fig. 9., its weakness is the error-free case, where on aligned streams all unpaired bits have the same sign. So it saves one and never releases it, which lowers PSNR slightly. However, since the target platform is error prone (and also we're already using schotastic computing so the error rate is expected to be high), the method in [3] is still significantly better then ours.

<img src="https://lh3.googleusercontent.com/d/1oDbGWntZzu92eBPw6j4L9JX7OCMlcxoc" width="800">

*Fig. 9. Error-free edge maps (top) and |output − reference| (bottom, scale 0–4/L) for no correction, the Lee et al. synchronizer [3] (D = 1, 4), and our detector (L = 256).*

Without errors, the synchronizer adds ~1/L of error (D = 1) wherever neighboring pixels differ, including the shape outlines, the gradient, and the blob, since the unpaired bit it saves is never released. Our detector never triggers and leaves the output identical to the uncorrected one.

**Summary.** Generating the shared bitstreams with vdC instead of random numbers lowers the edge-detection error from ~$\frac{1}{\sqrt{L}}$ to ~1/L convergence (5.8× lower RMSE at L = 256), given that the MUX select uses a separate sequence. Bit-shift error has a larger impact on the SC-based edge detection results compared to bit-flip error. We devised an mechanism to detect and restore the shifted bitstream pairs and demonstrated successful restoration at lower shift probability even with the presence of bit-flip error. However, in interns of performance, the synchronizer in [3] restores them more effectively on high shift error rate with lower cost.

## References

[1] A. Alaghi and J. P. Hayes, "Exploiting correlation in stochastic circuit design," in *Proc. IEEE International Conference on Computer Design (ICCD)*, 2013.

[2] M. H. Najafi, D. J. Lilja, and M. Riedel, "Deterministic methods for stochastic computing using low-discrepancy sequences," in *Proc. IEEE/ACM International Conference on Computer-Aided Design (ICCAD)*, 2018. doi:10.1145/3240765.3240797

[3] V. T. Lee, A. Alaghi, and L. Ceze, "Correlation manipulating circuits for stochastic computing," in *Proc. Design, Automation & Test in Europe (DATE)*, 2018. arXiv:1803.04862

[4] S. Mitra, S. Banerjee, and M. K. Naskar, "ReCo1: A fault resilient technique of correlation sensitive stochastic designs," arXiv:2107.13827, 2021.
