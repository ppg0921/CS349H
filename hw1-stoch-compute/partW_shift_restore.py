# Part W: detecting and undoing bit-shift errors in correlated bitstreams
#
# Two streams encoded from the same number sequence r (a_i = r_i < a, b_i = r_i < b) are nested:
# if a >= b every 1 of b is also a 1 of a, so the pattern (a_i, b_i) = (0, 1) never occurs (and
# vice versa if b > a). A bit shift misaligns the streams and both disagreement patterns appear.
#
# Detector (per XOR pair, every clock cycle):
#   - sliding window of the last W cycles: c10 = #(a=1, b=0), c01 = #(a=0, b=1); v = min(c10, c01)
#   - if v >= THETA: test alignments {current, delay a one more cycle, delay b one more cycle} on
#     the last H raw bits of each stream (kept in a short shift register) and switch to the one
#     with the fewest violations (stay on ties). Then reset the window.
#   A flip creates isolated violations under every alignment, so the current alignment wins and
#   nothing changes; a shift creates violations only under the wrong alignment.
#
# Experiments:
#   D1  single stream pairs: detection rate / latency / false alarms / XOR error, with one injected
#       shift, with bit flips only, and with both
#   D2  Roberts-cross edge detection with shift errors: no fix vs. detector
#   D3  shift + flip errors together: can the detector tell them apart?
#
# usage: python partW_shift_restore.py

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import partW_edge_detection as ed

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "results", "partW", "shift_restore")

W = 32          # sliding-window length (cycles)
THETA = 3       # trigger when min(c10, c01) in the window reaches this
H = 16          # history (cycles) used to compare candidate alignments
MAX_OFF = 8     # longest delay line available for realignment

rng = np.random.default_rng(1)


# ---------------------------------------------------------------- error injection with ground truth

def bitshift_with_lag(s, p):
    """Part X shift model on the last axis; also returns the true lag of every output bit
    (output bit j is source bit j - lag[j])."""
    L = s.shape[-1]
    flat = s.reshape(-1, L)
    repeats = 1 + (rng.random(flat.shape, dtype=np.float32) < p)
    stretched = np.repeat(flat.ravel(), repeats.ravel())
    src_index = np.repeat(np.tile(np.arange(L), flat.shape[0]), repeats.ravel())
    row_len = repeats.sum(axis=1)
    starts = np.concatenate([[0], np.cumsum(row_len)[:-1]])
    idx = starts[:, None] + np.arange(L)[None, :]
    out = stretched[idx].reshape(s.shape)
    lag = (np.arange(L)[None, :] - src_index[idx]).reshape(s.shape)
    return out, lag


def single_shift(s, positions):
    """Exactly one shift per row, at the given index (bit duplicated, rest delayed, tail dropped)."""
    P, L = s.shape
    out = s.copy()
    lag = np.zeros((P, L), dtype=np.int64)
    for i, pos in enumerate(positions):
        out[i, pos + 1:] = s[i, pos:L - 1]
        lag[i, pos + 1:] = 1
    return out, lag


def bitflip(s, p):
    if p <= 0:
        return s
    return s ^ (rng.random(s.shape, dtype=np.float32) < p)


# ---------------------------------------------------------------- XOR with detect-and-realign

def xor_realign(A, B, enable=True, true_lag=None):
    """
    A, B: bool arrays (P, L), the raw (possibly shifted) XOR inputs.
    The circuit pairs A[t - max(o,0)] with B[t - max(-o,0)] where o is its current alignment
    (o > 0: a is delayed by o cycles; o < 0: b is delayed by -o cycles).
    true_lag: (P, L) array of the alignment that would be correct at each cycle (lag of B minus
    lag of A), used only for scoring.
    Returns the XOR output stream and statistics.
    """
    P, L = A.shape
    rows = np.arange(P)
    o = np.zeros(P, dtype=np.int64)
    ring10 = np.zeros((P, W), dtype=np.int32)
    ring01 = np.zeros((P, W), dtype=np.int32)
    c10 = np.zeros(P, dtype=np.int32)
    c01 = np.zeros(P, dtype=np.int32)
    out = np.zeros((P, L), dtype=np.uint8)
    n_switch = np.zeros(P, dtype=np.int64)
    first_switch = np.full(P, -1, dtype=np.int64)
    aligned = np.zeros(P, dtype=np.int64)

    for t in range(L):
        ia = np.clip(t - np.maximum(o, 0), 0, L - 1)
        ib = np.clip(t - np.maximum(-o, 0), 0, L - 1)
        a = A[rows, ia]
        b = B[rows, ib]
        out[:, t] = a ^ b
        if true_lag is not None:
            aligned += (o == true_lag[:, t])
        if not enable:
            continue

        n10 = (a & ~b).astype(np.int32)
        n01 = (~a & b).astype(np.int32)
        slot = t % W
        c10 += n10 - ring10[:, slot]
        c01 += n01 - ring01[:, slot]
        ring10[:, slot] = n10
        ring01[:, slot] = n01

        trig = np.nonzero(np.minimum(c10, c01) >= THETA)[0]
        if trig.size == 0:
            continue
        ks = np.clip(np.arange(t - H + 1, t + 1), 0, L - 1)[None, :]
        cands = [o[trig], o[trig] + 1, o[trig] - 1]       # current first: ties keep current
        viol = []
        for cand in cands:
            cand = np.clip(cand, -MAX_OFF, MAX_OFF)[:, None]
            a_ = A[trig[:, None], np.clip(ks - np.maximum(cand, 0), 0, L - 1)]
            b_ = B[trig[:, None], np.clip(ks - np.maximum(-cand, 0), 0, L - 1)]
            viol.append(np.minimum((a_ & ~b_).sum(1), (~a_ & b_).sum(1)))
        best = np.argmin(np.stack(viol), axis=0)
        new_o = np.clip(np.stack(cands)[best, np.arange(trig.size)], -MAX_OFF, MAX_OFF)
        changed = new_o != o[trig]
        sw = trig[changed]
        o[sw] = new_o[changed]
        n_switch[sw] += 1
        first_switch[sw[first_switch[sw] < 0]] = t
        # reset the window for every triggered pair
        ring10[trig] = 0
        ring01[trig] = 0
        c10[trig] = 0
        c01[trig] = 0

    stats = dict(n_switch=n_switch, first_switch=first_switch,
                 aligned_frac=aligned / L if true_lag is not None else None)
    return out, stats


# ---------------------------------------------------------------- D1: stream pairs

def d1_pairs(seq, P=4000, L=1024):
    print("\n==== D1: single stream pairs, %s r, L=%d, %d random (a, b) pairs, W=%d THETA=%d H=%d ===="
          % (seq, L, P, W, THETA, H))
    a_val = rng.random(P)
    b_val = rng.random(P)
    r = ed.van_der_corput(L) if seq == "vdc" else rng.random(L)
    A = a_val[:, None] < r[None, :]
    B = b_val[:, None] < r[None, :]
    target = np.abs(a_val - b_val)
    shift_pos = rng.integers(L // 4, 3 * L // 4, size=P)

    def report(name, A_in, B_in, lag):
        res = {}
        for enable in [False, True]:
            out, st = xor_realign(A_in, B_in, enable=enable, true_lag=lag)
            err = np.abs(out.mean(1) - target)
            res[enable] = (err, st)
        err0, st0 = res[False]
        err1, st1 = res[True]
        print("-- %s" % name)
        print("   mean |XOR - |a-b||: no fix %.4f -> detector %.4f" % (err0.mean(), err1.mean()))
        print("   cycles with correct alignment: no fix %.1f%% -> detector %.1f%%"
              % (100 * st0["aligned_frac"].mean(), 100 * st1["aligned_frac"].mean()))
        print("   pairs with >=1 realignment: %.1f%%, mean realignments/pair %.3f"
              % (100 * np.mean(st1["n_switch"] > 0), st1["n_switch"].mean()))
        return res

    # one shift in B at a known position
    Bs, lag = single_shift(B, shift_pos)
    res = report("one shift in b", A, Bs, lag)
    st = res[True][1]
    detected = st["first_switch"] >= 0
    latency = st["first_switch"][detected] - shift_pos[detected]
    print("   detected: %.1f%% of pairs; latency (cycles after the shift): median %d, 90th pct %d"
          % (100 * detected.mean(), np.median(latency), np.percentile(latency, 90)))
    undetected = ~detected
    print("   undetected pairs: mean |a-b| = %.3f, mean min(a,b,1-a,1-b) = %.3f, their no-fix XOR error %.4f"
          % (np.abs(a_val - b_val)[undetected].mean(),
             np.minimum.reduce([a_val, b_val, 1 - a_val, 1 - b_val])[undetected].mean(),
             res[False][0][undetected].mean()))

    # flips only (no shift): false alarms?
    for p in [1e-3, 1e-2, 5e-2]:
        report("bit flips only, p=%g (no shift)" % p, bitflip(A, p), bitflip(B, p), np.zeros((P, L), int))
    # one shift + flips
    for p in [1e-3, 1e-2]:
        report("one shift in b + bit flips p=%g" % p, bitflip(A, p), bitflip(Bs, p), lag)

    # timeline example for the plot: a=0.7, b=0.3, shift at 300
    a1, b1 = np.array([0.7]), np.array([0.3])
    A1 = a1[:, None] < r[None, :]
    B1 = b1[:, None] < r[None, :]
    B1s, lag1 = single_shift(B1, [300])
    return A1, B1s, lag1


def window_violations(A, B, o_series=None):
    # min(c10, c01) over a trailing window of W cycles, for plotting
    n10 = (A & ~B).astype(int)
    n01 = (~A & B).astype(int)
    k = np.ones(W, dtype=int)
    c10 = np.convolve(n10, k)[:len(n10)]
    c01 = np.convolve(n01, k)[:len(n01)]
    return np.minimum(c10, c01)


def plot_timeline(A1, B1s, lag1, path):
    L = A1.shape[1]
    # no fix: raw pairing; with detector: rebuild the pairing it chose
    v_nofix = window_violations(A1[0], B1s[0])
    out, st = xor_realign(A1, B1s, enable=True, true_lag=lag1)
    t_fix = int(st["first_switch"][0])
    A_al = A1[0].copy()
    if t_fix >= 0:
        A_al[t_fix:] = A1[0][t_fix - 1:L - 1]       # a delayed by one cycle from t_fix on
    v_fix = window_violations(A_al, B1s[0])
    t = np.arange(L)
    show = slice(200, 520)
    fig, ax = plt.subplots(figsize=(7.5, 4.4), facecolor=ed.SURFACE)
    ed.style_axes(ax)
    ax.plot(t[show], v_nofix[show], color=ed.SERIES[0], linewidth=2, label="no fix")
    ax.plot(t[show], v_fix[show], color=ed.SERIES[1], linewidth=2, label="with detector")
    ax.axvline(300, color=ed.TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.annotate("shift injected (t=300)", (300, ax.get_ylim()[1] * 0.97), xytext=(-4, 0),
                textcoords="offset points", fontsize=9, color=ed.TEXT_SECONDARY, va="top", ha="right")
    if t_fix >= 0:
        ax.axvline(t_fix, color=ed.SERIES[1], linewidth=1, linestyle=":")
        ax.annotate("realigned (t=%d)" % t_fix, (t_fix, ax.get_ylim()[1] * 0.55), xytext=(4, 0),
                    textcoords="offset points", fontsize=9, color=ed.TEXT_SECONDARY, va="top")
    ax.axhline(THETA, color=ed.GRID, linewidth=1)
    ax.set_xlabel("clock cycle", color=ed.TEXT_PRIMARY)
    ax.set_ylabel("min(c10, c01) in last %d cycles" % W, color=ed.TEXT_PRIMARY)
    ax.set_title("Violation count for one pair (a=0.7, b=0.3, van der Corput r)",
                 color=ed.TEXT_PRIMARY, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, labelcolor=ed.TEXT_PRIMARY, loc="center right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=ed.SURFACE)
    plt.close(fig)
    return t_fix


# ---------------------------------------------------------------- D2/D3: edge detection

def sc_roberts_shift(img, L, shift_p=0.0, flip_p=0.0, detector=False, mux_shift=True):
    """vdC-encoded Roberts cross (as in partW_edge_detection, vdC r + base-3 select) with shifts on
    the second input of each XOR (and the MUX), flips on stored streams and gate outputs, and
    optionally the detect-and-realign circuit in front of each XOR."""
    r = ed.van_der_corput(L)
    S = bitflip(img[..., None] < r, flip_p)
    a, d = S[:-1, :-1], S[1:, 1:]
    b, c = S[1:, :-1], S[:-1, 1:]
    Hh, Ww = a.shape[:2]
    stats = []
    xs = []
    for p_in, q_in in [(a, d), (b, c)]:
        P_ = p_in.reshape(-1, L)
        Q_, lag = bitshift_with_lag(q_in.reshape(-1, L), shift_p)
        out, st = xor_realign(P_, Q_, enable=detector, true_lag=lag)
        xs.append(bitflip(out.astype(bool), flip_p).reshape(Hh, Ww, L))
        stats.append(st)
    x1, x2 = xs
    if mux_shift and shift_p > 0:
        x2, _ = bitshift_with_lag(x2.reshape(-1, L), shift_p)
        x2 = x2.reshape(Hh, Ww, L)
    sel = ed.van_der_corput(L, base=3) < 0.5
    out = bitflip(np.where(sel, x1, x2), flip_p)
    aligned = np.mean([st["aligned_frac"].mean() for st in stats])
    switches = np.mean([st["n_switch"].mean() for st in stats])
    return out.mean(-1), aligned, switches


def main():
    global rng
    os.makedirs(OUT_DIR, exist_ok=True)
    ed.rng = rng

    # ---- D1
    d1_pairs("random")
    A1, B1s, lag1 = d1_pairs("vdc")
    t_fix = plot_timeline(A1, B1s, lag1, os.path.join(OUT_DIR, "D1_violation_timeline.png"))
    print("\ntimeline example (a=0.7, b=0.3, shift at t=300): realigned at t=%d" % t_fix)

    # ---- D2: edge detection with shift errors
    img = ed.make_test_image(128)
    ref = ed.roberts_reference(img)
    edge_vmax = ref.max()
    L = 256
    probs = [1e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    print("\n==== D2: edge detection with shift errors (L=%d, vdC r + base-3 select) ====" % L)
    clean, _, _ = sc_roberts_shift(img, L)
    print("no errors: PSNR %.2f dB" % ed.psnr(clean, ref))
    print("%-34s" % "shift p" + "".join("%9g" % p for p in probs))
    rows = {
        "no fix": dict(detector=False),
        "detector": dict(detector=True),
        "detector, no shifts at MUX input": dict(detector=True, mux_shift=False),
    }
    psnrs = {k: [] for k in rows}
    aligned = {k: [] for k in rows}
    maps = {}
    for name, cfg in rows.items():
        for p in probs:
            out, al, sw = sc_roberts_shift(img, L, shift_p=p, **cfg)
            psnrs[name].append(ed.psnr(out, ref))
            aligned[name].append(al)
            maps[(name, p)] = out
        print("%-34s" % (name + " PSNR") + "".join("%9.2f" % v for v in psnrs[name]))
    for name in rows:
        print("%-34s" % (name + " aligned %") + "".join("%9.1f" % (100 * v) for v in aligned[name]))

    ed.line_chart(os.path.join(OUT_DIR, "D2_psnr_vs_shift_rate.png"), probs,
                  [(name, psnrs[name]) for name in ["no fix", "detector"]],
                  "per-bit shift probability", "PSNR vs. reference (dB)",
                  "Edge detection under shift errors: detect-and-realign", logx=10)
    grid, titles = [], []
    for name in ["no fix", "detector"]:
        for p in [1e-3, 1e-2, 3e-2]:
            grid.append(np.clip(maps[(name, p)] / edge_vmax, 0, 1))
            titles.append("%s\nshift p=%g" % (name, p))
    ed.image_grid(os.path.join(OUT_DIR, "D2_edge_maps.png"), grid, titles, ncols=3)

    # ---- D3: shifts and flips together
    print("\n==== D3: shifts + flips (L=%d) ====" % L)
    print("%-28s %-10s %9s %9s %11s %11s" % ("errors", "", "PSNR", "", "aligned %", "realign/XOR"))
    combos = [(0, 1e-3), (0, 1e-2), (0, 3e-2), (1e-3, 1e-3), (1e-3, 1e-2), (1e-2, 1e-3), (1e-2, 1e-2)]
    d3 = []
    for sp, fp in combos:
        o0, al0, sw0 = sc_roberts_shift(img, L, shift_p=sp, flip_p=fp, detector=False)
        o1, al1, sw1 = sc_roberts_shift(img, L, shift_p=sp, flip_p=fp, detector=True)
        d3.append((sp, fp, o0, o1))
        label = "shift %g, flip %g" % (sp, fp)
        print("%-28s %-10s %9.2f %9s %11.1f %11.3f" % (label, "no fix", ed.psnr(o0, ref), "", 100 * al0, sw0))
        print("%-28s %-10s %9.2f %9s %11.1f %11.3f" % ("", "detector", ed.psnr(o1, ref), "", 100 * al1, sw1))
    grid, titles = [], []
    for sp, fp, o0, o1 in d3:
        if (sp, fp) in [(0, 1e-2), (1e-2, 1e-2)]:
            grid += [np.clip(o0 / edge_vmax, 0, 1), np.clip(o1 / edge_vmax, 0, 1)]
            titles += ["shift %g, flip %g\nno fix" % (sp, fp), "shift %g, flip %g\ndetector" % (sp, fp)]
    ed.image_grid(os.path.join(OUT_DIR, "D3_edge_maps_shift_and_flip.png"), grid, titles, ncols=2)


if __name__ == "__main__":
    main()
