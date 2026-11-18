# Part W: comparison with prior work -- the SC synchronizer of
#   V. T. Lee, A. Alaghi, L. Ceze, "Correlation Manipulating Circuits for Stochastic Computing",
#   DATE 2018 (arXiv:1803.04862)
#
# Synchronizer (their Fig. 3a, save depth D): saved-bit counter s in [-D, D]
#   (s > 0: s unpaired X 1s saved, s < 0: -s unpaired Y 1s saved)
#   x == y              -> pass (x, y)
#   x=1, y=0:  s < 0    -> output (1, 1), s += 1      (pair with a saved Y bit)
#              s < D    -> output (0, 0), s += 1      (save the unpaired X bit)
#              s == D   -> pass (1, 0)                (save slot full)
#   x=0, y=1:  symmetric
# D = 1 is exactly the 3-state FSM of Fig. 3a. Series composition = several D=1 units in a row.
#
# Experiments:
#   R1  reproduce Table II (synchronizer rows): average SCC in/out and bias, N=256, all input values
#   C1  stream pairs with one injected shift (+ flips): XOR error, synchronizer vs. our detector
#   C2  Roberts-cross edge detection with shift / flip errors: PSNR for every method
#   C3  edge maps with both shift and flip errors for every method (python partW_lee_sync.py combined)
#   C4  error-free case: edge maps and error maps for every method (python partW_lee_sync.py clean)
#
# usage: python partW_lee_sync.py

import os
import numpy as np

import partW_edge_detection as ed
import partW_shift_restore as sr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "results", "partW", "lee_sync")


# ---------------------------------------------------------------- synchronizer

def synchronizer(X, Y, D=1):
    """X, Y: bool arrays (P, L). Returns synchronized (X', Y')."""
    P, L = X.shape
    s = np.zeros(P, dtype=np.int64)
    Xo = np.zeros_like(X)
    Yo = np.zeros_like(Y)
    for t in range(L):
        x, y = X[:, t], Y[:, t]
        xo, yo = x.copy(), y.copy()
        m10 = x & ~y
        m01 = ~x & y
        # x=1, y=0
        pair = m10 & (s < 0)
        save = m10 & (s >= 0) & (s < D)
        xo[pair], yo[pair] = True, True
        xo[save], yo[save] = False, False
        s[pair | save] += 1
        # x=0, y=1
        pair = m01 & (s > 0)
        save = m01 & (s <= 0) & (s > -D)
        xo[pair], yo[pair] = True, True
        xo[save], yo[save] = False, False
        s[pair | save] -= 1
        Xo[:, t], Yo[:, t] = xo, yo
    return Xo, Yo


def sync_series(X, Y, k):
    for _ in range(k):
        X, Y = synchronizer(X, Y, D=1)
    return X, Y


def scc(X, Y):
    """Stochastic computing correlation (Alaghi & Hayes) per row; 0 where undefined."""
    N = X.shape[1]
    a = (X & Y).sum(1).astype(np.float64)
    b = (X & ~Y).sum(1).astype(np.float64)
    c = (~X & Y).sum(1).astype(np.float64)
    d = (~X & ~Y).sum(1).astype(np.float64)
    num = a * d - b * c
    pos_den = N * np.minimum(a + b, a + c) - (a + b) * (a + c)
    neg_den = (a + b) * (a + c) - N * np.maximum(a - d, 0)
    den = np.where(num > 0, pos_den, neg_den)
    out = np.zeros_like(num)
    ok = den != 0
    out[ok] = num[ok] / den[ok]
    return out


# ---------------------------------------------------------------- number sources used in Table II

def lfsr8(L, seed=1):
    # 8-bit maximal-length Fibonacci LFSR (x^8 + x^6 + x^5 + x^4 + 1), period 255
    state, vals = seed, []
    for _ in range(L):
        vals.append(state / 256.0)
        bit = ((state >> 7) ^ (state >> 5) ^ (state >> 4) ^ (state >> 3)) & 1
        state = ((state << 1) | bit) & 0xFF
    return np.array(vals)


def source(name, L):
    if name == "VDC":
        return ed.van_der_corput(L, 2)
    if name == "Halton":
        return ed.van_der_corput(L, 3)     # second Halton dimension (base 3)
    if name == "LFSR":
        return lfsr8(L)
    raise ValueError(name)


def r1_table2(N=256):
    print("==== R1: reproduce Table II synchronizer rows (N=%d, all %d x %d input values) ===="
          % (N, N + 1, N + 1))
    vals = np.arange(N + 1) / N
    xv, yv = np.meshgrid(vals, vals, indexing="ij")
    xv, yv = xv.ravel(), yv.ravel()
    paper = {("VDC", "Halton"): (-0.048, 0.996), ("LFSR", "VDC"): (-0.062, 0.903)}
    print("%-14s %10s %10s %10s %10s %10s %10s"
          % ("X RNG/Y RNG", "SCC in", "paper in", "SCC out", "paper out", "X' bias", "Y' bias"))
    for (rx, ry), (p_in, p_out) in paper.items():
        X = xv[:, None] < source(rx, N)[None, :]
        Y = yv[:, None] < source(ry, N)[None, :]
        Xs, Ys = synchronizer(X, Y, D=1)
        bias_x = (Xs.mean(1) - X.mean(1)).mean()
        bias_y = (Ys.mean(1) - Y.mean(1)).mean()
        print("%-14s %10.3f %10.3f %10.3f %10.3f %10.4f %10.4f"
              % (rx + "/" + ry, scc(X, Y).mean(), p_in, scc(Xs, Ys).mean(), p_out, bias_x, bias_y))
    print("(SCC counted as 0 where undefined, i.e. when a stream is all 0s or all 1s)")


# ---------------------------------------------------------------- C1: stream pairs

def xor_with(method, A, B, lag=None):
    if method == "no fix":
        out, _ = sr.xor_realign(A, B, enable=False)
        return out
    if method == "our detector":
        out, _ = sr.xor_realign(A, B, enable=True, true_lag=lag)
        return out
    if method.startswith("sync D="):
        As, Bs = synchronizer(A, B, D=int(method.split("=")[1]))
    elif method.startswith("sync 2x series"):
        As, Bs = sync_series(A, B, 2)
    else:
        raise ValueError(method)
    return (As ^ Bs).astype(np.uint8)


METHODS = ["no fix", "sync D=1", "sync D=2", "sync D=4", "sync 2x series", "our detector"]


def c1_pairs(P=4000, L=1024):
    print("\n==== C1: stream pairs (vdC r, L=%d, %d random (a,b)), mean |XOR - |a-b|| ====" % (L, P))
    rng = np.random.default_rng(7)
    a_val, b_val = rng.random(P), rng.random(P)
    r = ed.van_der_corput(L)
    A = a_val[:, None] < r[None, :]
    B = b_val[:, None] < r[None, :]
    target = np.abs(a_val - b_val)
    shift_pos = rng.integers(L // 4, 3 * L // 4, size=P)
    Bs, lag = sr.single_shift(B, shift_pos)
    scenarios = [("clean (no errors)", A, B, np.zeros((P, L), int)),
                 ("one shift", A, Bs, lag)]
    for p in [1e-2, 5e-2]:
        sr.rng = np.random.default_rng(11)
        Af, Bf = sr.bitflip(A, p), sr.bitflip(B, p)
        scenarios.append(("flips p=%g" % p, Af, Bf, np.zeros((P, L), int)))
        sr.rng = np.random.default_rng(11)
        Af, Bsf = sr.bitflip(A, p), sr.bitflip(Bs, p)
        scenarios.append(("one shift + flips p=%g" % p, Af, Bsf, lag))
    print("%-26s" % "scenario" + "".join("%15s" % m for m in METHODS))
    for name, A_, B_, lag_ in scenarios:
        row = "%-26s" % name
        for m in METHODS:
            out = xor_with(m, A_, B_, lag_)
            row += "%15.4f" % np.abs(out.mean(1) - target).mean()
        print(row)


# ---------------------------------------------------------------- C2: edge detection

def roberts_method(img, L, method, shift_p=0.0, flip_p=0.0, seed=0):
    """vdC Roberts cross with shifts on the second XOR input (and MUX input) and flips on stored
    streams + gate outputs; `method` handles the XOR inputs. The same seed gives every method the
    identical error pattern."""
    sr.rng = np.random.default_rng(seed)
    r = ed.van_der_corput(L)
    S = sr.bitflip(img[..., None] < r, flip_p)
    a, d = S[:-1, :-1], S[1:, 1:]
    b, c = S[1:, :-1], S[:-1, 1:]
    Hh, Ww = a.shape[:2]
    xs = []
    for p_in, q_in in [(a, d), (b, c)]:
        P_ = p_in.reshape(-1, L)
        Q_, lag = sr.bitshift_with_lag(q_in.reshape(-1, L), shift_p)
        out = xor_with(method, P_, Q_, lag)
        xs.append(sr.bitflip(out.astype(bool), flip_p).reshape(Hh, Ww, L))
    x1, x2 = xs
    if shift_p > 0:
        x2, _ = sr.bitshift_with_lag(x2.reshape(-1, L), shift_p)
        x2 = x2.reshape(Hh, Ww, L)
    sel = ed.van_der_corput(L, base=3) < 0.5
    return sr.bitflip(np.where(sel, x1, x2), flip_p).mean(-1)


def c2_edges(L=256):
    img = ed.make_test_image(128)
    ref = ed.roberts_reference(img)
    print("\n==== C2: edge detection PSNR (dB), L=%d, vdC r + base-3 select ====" % L)
    scenarios = [("no errors", 0, 0)]
    scenarios += [("shift %g" % p, p, 0) for p in [1e-4, 1e-3, 3e-3, 1e-2, 3e-2]]
    scenarios += [("flip %g" % p, 0, p) for p in [1e-3, 1e-2, 3e-2]]
    scenarios += [("shift %g + flip %g" % (sp, fp), sp, fp)
                  for sp, fp in [(1e-3, 1e-3), (1e-3, 1e-2), (1e-2, 1e-2)]]
    print("%-26s" % "errors" + "".join("%15s" % m for m in METHODS))
    psnr_shift = {m: [] for m in METHODS}
    maps = {}
    for name, sp, fp in scenarios:
        row = "%-26s" % name
        for m in METHODS:
            out = roberts_method(img, L, m, sp, fp)
            v = ed.psnr(out, ref)
            row += "%15.2f" % v
            if fp == 0 and sp > 0:
                psnr_shift[m].append(v)
            maps[(name, m)] = out
        print(row)
    probs = [1e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    show = ["no fix", "sync D=1", "sync D=4", "our detector"]
    ed.line_chart(os.path.join(OUT_DIR, "C2_psnr_vs_shift_rate.png"), probs,
                  [(m, psnr_shift[m]) for m in show],
                  "per-bit shift probability", "PSNR vs. reference (dB)",
                  "Shift errors: Lee et al. synchronizer vs. our detector", logx=10)
    grid, titles = [], []
    for name in ["shift 0.001", "shift 0.01"]:
        for m in show:
            grid.append(np.clip(maps[(name, m)] / ref.max(), 0, 1))
            titles.append("%s\n%s" % (m, name))
    ed.image_grid(os.path.join(OUT_DIR, "C2_edge_maps.png"), grid, titles, ncols=4)


def c3_combined(L=256):
    # both shift and flip errors: every method sees the identical error pattern (seed=0, as in C2)
    img = ed.make_test_image(128)
    ref = ed.roberts_reference(img)
    show = ["no fix", "sync D=1", "sync D=4", "our detector"]
    cases = [(1e-3, 1e-2), (1e-2, 1e-2)]
    print("\n==== C3: shift + flip errors, edge maps (L=%d), PSNR (dB) ====" % L)
    print("%-26s" % "errors" + "".join("%15s" % m for m in show))
    grid, titles = [], []
    for sp, fp in cases:
        row = "%-26s" % ("shift %g + flip %g" % (sp, fp))
        for m in show:
            out = roberts_method(img, L, m, sp, fp)
            v = ed.psnr(out, ref)
            row += "%15.2f" % v
            grid.append(np.clip(out / ref.max(), 0, 1))
            titles.append("%s\nshift %g + flip %g\nPSNR %.1f dB" % (m, sp, fp, v))
        print(row)
    ed.image_grid(os.path.join(OUT_DIR, "C3_edge_maps_shift_and_flip.png"), grid, titles, ncols=4)


def c4_clean(L=256):
    # error-free case: the synchronizer's stuck saved bit vs. our detector (no errors injected)
    import matplotlib.pyplot as plt
    img = ed.make_test_image(128)
    ref = ed.roberts_reference(img)
    show = ["no fix", "sync D=1", "sync D=4", "our detector"]
    outs = {m: roberts_method(img, L, m) for m in show}
    edge = ref > 0
    print("\n==== C4: error-free streams (L=%d) ====" % L)
    print("%-14s %8s %22s %22s" % ("method", "PSNR", "mean |err| edge px", "mean |err| flat px"))
    for m in show:
        err = np.abs(outs[m] - ref)
        print("%-14s %8.2f %22.5f %22.5f" % (m, ed.psnr(outs[m], ref), err[edge].mean(), err[~edge].mean()))
    vmax = 4.0 / L
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.2), facecolor=ed.SURFACE)
    for j, m in enumerate(show):
        ax = axes[0, j]
        ax.imshow(np.clip(outs[m] / ref.max(), 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title("%s\nPSNR %.1f dB" % (m, ed.psnr(outs[m], ref)), fontsize=9, color=ed.TEXT_PRIMARY)
        ax.axis("off")
        ax = axes[1, j]
        im = ax.imshow(np.abs(outs[m] - ref), cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_title("|output − reference|", fontsize=9, color=ed.TEXT_PRIMARY)
        ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.91, top=0.92, bottom=0.02, wspace=0.05, hspace=0.18)
    pos = axes[1, 3].get_position()
    cax = fig.add_axes([0.925, pos.y0, 0.012, pos.height])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_ticks([0, 1.0 / L, 2.0 / L, 4.0 / L])
    cbar.set_ticklabels(["0", "1/L", "2/L", "≥4/L"])
    cbar.ax.tick_params(labelsize=8, colors=ed.TEXT_SECONDARY)
    fig.savefig(os.path.join(OUT_DIR, "C4_error_free.png"), dpi=150, facecolor=ed.SURFACE)
    plt.close(fig)


def main():
    import sys
    os.makedirs(OUT_DIR, exist_ok=True)
    if sys.argv[1:] == ["combined"]:
        c3_combined()
        return
    if sys.argv[1:] == ["clean"]:
        c4_clean()
        return
    r1_table2()
    c1_pairs()
    c2_edges()
    c3_combined()
    c4_clean()


if __name__ == "__main__":
    main()
