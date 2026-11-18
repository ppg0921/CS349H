# Part W: stochastic-computing Roberts-cross edge detection
#
#   G(i,j) = 1/2 * ( |I(i,j) - I(i+1,j+1)| + |I(i+1,j) - I(i,j+1)| )
#
# |a-b| is computed with a single XOR gate on *correlated* bitstreams (all pixels are
# encoded with the same number sequence r), and the 1/2*(.+.) with the usual MUX.
#
# Experiments:
#   E1  correlation matters: shared vs. independent random numbers
#   E2  accuracy vs. bitstream length: random vs. van der Corput (low-discrepancy) numbers
#   E3  robustness: bit flips / bit shifts (Part X error model) vs. 8-bit binary with bit flips
#
# usage: python partW_edge_detection.py [--image path/to/image.png] [--size 128] [--seed 0]

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "results", "partW")

# chart styling (validated categorical order: blue, orange, aqua, yellow)
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

rng = np.random.default_rng(0)


# ---------------------------------------------------------------- images

def make_test_image(n=128):
    # synthetic grayscale scene: gradient background, flat shapes, a soft blob
    y, x = np.mgrid[0:n, 0:n] / n
    img = 0.25 + 0.3 * x
    img[(x - 0.30) ** 2 + (y - 0.35) ** 2 < 0.18 ** 2] = 0.85
    img[(x > 0.55) & (x < 0.85) & (y > 0.12) & (y < 0.42)] = 0.10
    img[(y > 0.58) & (y < 0.90) & (np.abs(x - 0.68) < (y - 0.58) * 0.6)] = 0.65
    img += 0.25 * np.exp(-((x - 0.2) ** 2 + (y - 0.8) ** 2) / 0.008)
    img = np.clip(img, 0, 1)
    return np.round(img * 255) / 255      # 8-bit pixels, like a real image


def load_image(path, n):
    from PIL import Image
    im = Image.open(path).convert("L").resize((n, n))
    return np.asarray(im, dtype=np.float64) / 255


def roberts_reference(img):
    d1 = np.abs(img[:-1, :-1] - img[1:, 1:])
    d2 = np.abs(img[1:, :-1] - img[:-1, 1:])
    return 0.5 * (d1 + d2)


# ---------------------------------------------------------------- number sequences

def van_der_corput(L, base=2):
    # radical inverse of 0..L-1: 0, 1/2, 1/4, 3/4, 1/8, ... (base 2)
    idx = np.arange(L)
    r = np.zeros(L)
    f = 1.0 / base
    while idx.any():
        r += (idx % base) * f
        idx //= base
        f /= base
    return r


def encode(img, r):
    # bit = 1 iff r_i < pixel value; r has shape (L,) (shared) or (H, W, L) (per pixel)
    return (img[..., None] < r).astype(np.uint8)


# ---------------------------------------------------------------- non-idealities (Part X model, vectorized)

def bitflip(s, p):
    if p <= 0:
        return s
    return s ^ (rng.random(s.shape, dtype=np.float32) < p).astype(np.uint8)


def bitshift(s, p):
    # per index, with prob p the bit is duplicated and the stream is delayed; tail truncated
    if p <= 0:
        return s
    L = s.shape[-1]
    flat = s.reshape(-1, L)
    repeats = 1 + (rng.random(flat.shape, dtype=np.float32) < p)
    stretched = np.repeat(flat.ravel(), repeats.ravel())
    row_len = repeats.sum(axis=1)
    starts = np.concatenate([[0], np.cumsum(row_len)[:-1]])
    return stretched[starts[:, None] + np.arange(L)[None, :]].reshape(s.shape)


# ---------------------------------------------------------------- stochastic Roberts cross

def sc_roberts(img, L, seq="random", select="random", correlated=True, flip_p=0.0, shift_p=0.0,
               flip_storage_only=False):
    """
    seq:        "random" (uniform RNG) or "vdc" (van der Corput, base 2) numbers for pixel encoding
    select:     MUX select stream: "random", "halton3" (van der Corput base 3, a different
                low-discrepancy sequence) or "same" (reuse the pixel sequence -> correlated select)
    correlated: True  -> all pixels share one number sequence (needed for XOR = |a-b|)
                False -> every pixel has its own random numbers
    """
    H, W = img.shape
    if correlated:
        r = van_der_corput(L) if seq == "vdc" else rng.random(L)
    else:
        r = rng.random((H, W, L), dtype=np.float32)
    S = bitflip(encode(img, r), flip_p)               # storage error on the pixel streams

    a, d = S[:-1, :-1], S[1:, 1:]                     # diagonal 1
    b, c = S[1:, :-1], S[:-1, 1:]                     # diagonal 2
    op_flip = 0.0 if flip_storage_only else flip_p
    x1 = bitflip(a ^ bitshift(d, shift_p), op_flip)   # |a-d|; timing error: one input lags
    x2 = bitflip(b ^ bitshift(c, shift_p), op_flip)   # |b-c|

    if select == "random":
        sel = rng.random(x1.shape, dtype=np.float32) < 0.5
    elif select == "halton3":
        sel = van_der_corput(L, base=3) < 0.5
    elif select == "same":
        sel = r < 0.5
    else:
        raise ValueError(select)
    out = np.where(sel, x1, bitshift(x2, shift_p))    # 1/2*(x1 + x2)
    out = bitflip(out, op_flip)
    return out.mean(axis=-1)


def binary_roberts_with_flips(img, p, nbits=8):
    # conventional 8-bit pixels; each stored bit flips with probability p
    q = np.round(img * (2 ** nbits - 1)).astype(np.int64)
    mask = np.zeros_like(q)
    for k in range(nbits):
        mask |= (rng.random(q.shape) < p).astype(np.int64) << k
    return roberts_reference((q ^ mask) / (2 ** nbits - 1))


def rmse(x, ref):
    return float(np.sqrt(np.mean((x - ref) ** 2)))


def psnr(x, ref):
    return float(10 * np.log10(1.0 / max(np.mean((x - ref) ** 2), 1e-12)))


# ---------------------------------------------------------------- plotting helpers

def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT_SECONDARY)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def line_chart(path, xs, series, xlabel, ylabel, title, logx=None, logy=False, xticks=None):
    # logx: None for a linear x axis, or the log base (e.g. 2, 10)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor=SURFACE)
    style_axes(ax)
    for (label, ys), color in zip(series, SERIES):
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=label)
    if logx:
        ax.set_xscale("log", base=logx)
    if logy:
        ax.set_yscale("log")
    # direct labels at the line ends, nudged apart vertically so they don't collide
    ax.autoscale_view()
    ends = sorted(((ax.transData.transform((xs[-1], ys[-1]))[1], label, ys[-1])
                   for label, ys in series))
    min_gap_px = 13 * fig.dpi / 72
    placed = []
    for y_px, label, y in ends:
        target = y_px if not placed else max(y_px, placed[-1] + min_gap_px)
        placed.append(target)
        ax.annotate(label, (xs[-1], y), xytext=(8, (target - y_px) * 72 / fig.dpi),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT_PRIMARY)
    if xticks is not None:
        ax.set_xticks(xticks)
        ax.set_xticklabels([str(t) for t in xticks])
    ax.set_xlabel(xlabel, color=TEXT_PRIMARY)
    ax.set_ylabel(ylabel, color=TEXT_PRIMARY)
    ax.set_title(title, color=TEXT_PRIMARY, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY)
    ax.margins(x=0.02)
    fig.tight_layout()
    fig.subplots_adjust(right=0.78)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def image_grid(path, rows, titles, ncols, vmax=None):
    nrows = int(np.ceil(len(rows) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 3.1 * nrows), facecolor=SURFACE)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, im, t in zip(axes, rows, titles):
        ax.imshow(im, cmap="gray", vmin=0, vmax=vmax if vmax is not None else 1.0,
                  interpolation="nearest")
        ax.set_title(t, fontsize=9, color=TEXT_PRIMARY)
    fig.tight_layout(h_pad=1.5)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- experiments

def main():
    global rng
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=None, help="grayscale image to use (default: synthetic)")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(OUT_DIR, exist_ok=True)

    img = load_image(args.image, args.size) if args.image else make_test_image(args.size)
    ref = roberts_reference(img)
    edge_vmax = max(ref.max(), 1e-6)   # display edge maps on the reference's scale
    print("image: %s, %dx%d, reference edge range [%.3f, %.3f]"
          % (args.image or "synthetic", img.shape[0], img.shape[1], ref.min(), ref.max()))

    # ---- E1: correlation matters
    L = 256
    print("\n==== E1: correlated vs. independent encoding (L=%d, random numbers) ====" % L)
    corr = sc_roberts(img, L, seq="random", correlated=True)
    indep = sc_roberts(img, L, seq="random", correlated=False)
    # prediction for independent streams: XOR gives a + b - 2ab instead of |a-b|
    A, D, B, C = img[:-1, :-1], img[1:, 1:], img[1:, :-1], img[:-1, 1:]
    indep_pred = 0.5 * ((A + D - 2 * A * D) + (B + C - 2 * B * C))
    print("shared r      : RMSE vs reference = %.4f" % rmse(corr, ref))
    print("independent r : RMSE vs reference = %.4f   (vs a+b-2ab prediction: %.4f)"
          % (rmse(indep, ref), rmse(indep, indep_pred)))
    image_grid(os.path.join(OUT_DIR, "E1_correlation.png"),
               [img, ref / edge_vmax, np.clip(corr / edge_vmax, 0, 1), np.clip(indep, 0, 1)],
               ["input image", "reference edges", "SC, shared r (L=%d)" % L,
                "SC, independent r (L=%d)\nshown on full 0-1 scale" % L], ncols=4)

    # ---- E2: accuracy vs length
    print("\n==== E2: RMSE vs. bitstream length (mean of 5 runs) ====")
    lengths = [16, 32, 64, 128, 256, 512, 1024, 2048]
    configs = [
        ("random r, random select", dict(seq="random", select="random")),
        ("vdC r, random select", dict(seq="vdc", select="random")),
        ("vdC r, Halton-3 select", dict(seq="vdc", select="halton3")),
        ("vdC r, same-seq select", dict(seq="vdc", select="same")),
    ]
    results = {name: [] for name, _ in configs}
    maps = {}
    ntrials = 5   # average RMSE over runs (the vdC + Halton-3 config is deterministic)
    print("%-26s" % "L" + "".join("%9d" % l for l in lengths))
    for name, cfg in configs:
        for l in lengths:
            errs = []
            for _ in range(ntrials):
                out = sc_roberts(img, l, **cfg)
                errs.append(rmse(out, ref))
            results[name].append(float(np.mean(errs)))
            maps[(name, l)] = out
        print("%-26s" % name + "".join("%9.4f" % e for e in results[name]))
    print("log-log slope of RMSE vs L (random-like: -0.5, low-discrepancy ideal: -1):")
    for name, _ in configs:
        slope = np.polyfit(np.log(lengths), np.log(results[name]), 1)[0]
        print("  %-26s slope = %+.2f" % (name, slope))
    line_chart(os.path.join(OUT_DIR, "E2_rmse_vs_length.png"), lengths,
               [(name, results[name]) for name, _ in configs],
               "bitstream length L", "RMSE vs. reference edge map",
               "Edge-map error vs. bitstream length", logx=2, logy=True, xticks=lengths)
    show_L = [16, 64, 256, 1024]
    grid, titles = [], []
    for name in ["random r, random select", "vdC r, Halton-3 select"]:
        for l in show_L:
            grid.append(np.clip(maps[(name, l)] / edge_vmax, 0, 1))
            titles.append("%s\nL=%d" % (name, l))
    image_grid(os.path.join(OUT_DIR, "E2_edge_maps_vs_length.png"), grid, titles, ncols=4)

    # ---- E3: robustness to non-idealities
    L = 256
    probs = [1e-4, 1e-3, 1e-2, 3e-2, 1e-1]
    print("\n==== E3: PSNR (dB) vs. per-bit error probability (SC: L=%d, vdC r + Halton-3 select) ====" % L)
    clean = sc_roberts(img, L, seq="vdc", select="halton3")
    print("error-free: SC PSNR = %.2f dB, 8-bit binary PSNR = inf (exact)" % psnr(clean, ref))
    rows = {
        "8-bit binary, bit flips": lambda p: binary_roberts_with_flips(img, p),
        "SC, bit flips (storage)": lambda p: sc_roberts(img, L, seq="vdc", select="halton3",
                                                        flip_p=p, flip_storage_only=True),
        "SC, bit flips (all)": lambda p: sc_roberts(img, L, seq="vdc", select="halton3", flip_p=p),
        "SC, bit shifts": lambda p: sc_roberts(img, L, seq="vdc", select="halton3", shift_p=p),
    }
    psnrs = {k: [] for k in rows}
    examples = {}
    print("%-26s" % "p" + "".join("%9g" % p for p in probs))
    for name, fn in rows.items():
        for p in probs:
            out = fn(p)
            psnrs[name].append(psnr(out, ref))
            examples[(name, p)] = out
        print("%-26s" % name + "".join("%9.2f" % v for v in psnrs[name]))
    line_chart(os.path.join(OUT_DIR, "E3_psnr_vs_error_rate.png"), probs,
               [(name, psnrs[name]) for name in rows],
               "per-bit error probability", "PSNR vs. reference (dB, higher is better)",
               "Edge-map quality under hardware errors", logx=10)
    grid, titles = [], []
    for name in ["8-bit binary, bit flips", "SC, bit flips (all)", "SC, bit shifts"]:
        for p in [1e-3, 1e-2, 1e-1]:
            grid.append(np.clip(examples[(name, p)] / edge_vmax, 0, 1))
            titles.append("%s\np=%g" % (name, p))
    image_grid(os.path.join(OUT_DIR, "E3_edge_maps_with_errors.png"), grid, titles, ncols=3)


if __name__ == "__main__":
    main()
