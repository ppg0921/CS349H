# Part W (Bernstein direction): computing f(x) with stochastic logic via Bernstein polynomials
#
#   f(x) ~= sum_k b_k * B_k(x),   B_k(x) = C(n,k) x^k (1-x)^(n-k),   b_k in [0,1]
#
# Circuit (ReSC, Qian et al., IEEE TC 2011): n copies of the x bitstream; each cycle, count the 1s
# among the n copies (k), and output that cycle's bit of coefficient stream b_k.
# P(count = k) = B_k(x), so P(output = 1) = sum_k b_k B_k(x).
#
# Experiments:
#   V1  correctness on polynomials with known Bernstein coefficients (mean and std vs. theory)
#   V2  gamma correction x^0.45: approximation error vs. degree n, sampled vs. fitted coefficients
#   B1  one bitstream + delayed copies instead of n independent copies (vs. independent / reused)
#
# usage: python partW_bernstein.py

import os
from math import comb
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import lsq_linear

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "results", "partW", "bernstein")

# chart styling (validated categorical order: blue, orange, aqua, yellow)
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

rng = np.random.default_rng(0)


# ---------------------------------------------------------------- Bernstein math

def bernstein_basis(n, x):
    # returns array of shape (n+1, len(x)): B_k(x) for k = 0..n
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    return np.array([comb(n, k) * x ** k * (1 - x) ** (n - k) for k in range(n + 1)])


def bernstein_poly(b, x):
    # exact value of sum_k b_k B_k(x) (no stochastic noise)
    return b @ bernstein_basis(len(b) - 1, x)


def coeffs_sampled(f, n):
    # simple choice: b_k = f(k/n)
    return np.array([f(k / n) for k in range(n + 1)])


def coeffs_fitted(f, n, npoints=201):
    # least-squares fit of b on a grid of x, constrained to b_k in [0,1]
    xs = np.linspace(0, 1, npoints)
    A = bernstein_basis(n, xs).T
    return lsq_linear(A, f(xs), bounds=(0, 1)).x


# ---------------------------------------------------------------- stochastic circuit

def sc_bernstein(x, b, L, copies="independent", ntrials=1):
    """
    Stochastic evaluation of sum_k b_k B_k(x). Returns ntrials output values.
    copies: "independent" -> n independently generated x bitstreams (n RNGs)
            "delayed"     -> one (L+n-1)-bit x stream; copy j is the stream delayed by j bits
            "reused"      -> the same x stream used n times (fully correlated copies)
    The coefficient streams share one RNG: only one coefficient is used per cycle, so they only
    need to be independent of the count, not of each other.
    """
    n = len(b) - 1
    if copies == "independent":
        X = rng.random((ntrials, n, L), dtype=np.float32) < x
        count = X.sum(axis=1)
    elif copies == "delayed":
        s = (rng.random((ntrials, L + n - 1), dtype=np.float32) < x).astype(np.int32)
        csum = np.concatenate([np.zeros((ntrials, 1), np.int32), np.cumsum(s, axis=1)], axis=1)
        count = csum[:, n:n + L] - csum[:, 0:L]          # sum of s[i .. i+n-1] (sliding window)
    elif copies == "reused":
        s = rng.random((ntrials, L), dtype=np.float32) < x
        count = n * s.astype(np.int32)                  # every copy identical: count is 0 or n
    else:
        raise ValueError(copies)
    u = rng.random((ntrials, L), dtype=np.float32)      # coefficient-stream RNG
    out = u < np.asarray(b, dtype=np.float32)[count]    # bit of the selected coefficient stream
    return out.mean(axis=1)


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


def finish(fig, ax, path, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, color=TEXT_PRIMARY)
    ax.set_ylabel(ylabel, color=TEXT_PRIMARY)
    ax.set_title(title, color=TEXT_PRIMARY, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_line(ax, xs, ys, color, label, marker="o", linestyle="-", markersize=6):
    ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=markersize if marker else 0,
            markeredgecolor=SURFACE, markeredgewidth=1.5, linestyle=linestyle, label=label)


# ---------------------------------------------------------------- experiments

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    L = 1024
    ntrials = 2000
    xs = np.round(np.linspace(0.0, 1.0, 11), 2)

    # ---- V1: correctness on polynomials with known Bernstein coefficients
    print("==== V1: correctness (L=%d, %d trials, independent copies) ====" % (L, ntrials))
    tests = [
        ("x^2", np.array([0, 0, 1.0]), lambda x: x ** 2),
        ("1/2*(x^2+x)", np.array([0, 0.25, 1.0]), lambda x: 0.5 * (x ** 2 + x)),
        ("x (n=2)", np.array([0, 0.5, 1.0]), lambda x: x),
        ("random b, n=4", np.round(rng.random(5), 3), None),
        ("random b, n=6", np.round(rng.random(7), 3), None),
    ]
    for name, b, closed_form in tests:
        if closed_form is not None:
            # check the Bernstein coefficients really represent the closed form
            assert np.allclose(bernstein_poly(b, xs), closed_form(xs))
        print("-- %s, b = %s" % (name, np.array2string(b, precision=3)))
        print("   %5s %9s %9s %9s %9s %9s" % ("x", "exact", "SC mean", "bias", "SC std", "theory std"))
        max_z = 0.0
        for x in xs:
            exact = float(bernstein_poly(b, x)[0])
            vals = sc_bernstein(x, b, L, "independent", ntrials)
            theory_std = np.sqrt(exact * (1 - exact) / L)
            bias = vals.mean() - exact
            if theory_std > 0:
                max_z = max(max_z, abs(bias) / (theory_std / np.sqrt(ntrials)))
            print("   %5.2f %9.4f %9.4f %+9.5f %9.5f %9.5f"
                  % (x, exact, vals.mean(), bias, vals.std(), theory_std))
        print("   max |bias| / standard error = %.2f  (< ~3 means consistent with zero bias)" % max_z)

    # ---- V2: gamma correction, approximation error vs degree
    gamma = lambda x: np.power(x, 0.45)
    fine = np.linspace(0, 1, 1001)
    print("\n==== V2: gamma correction f(x)=x^0.45, max |Bernstein poly - f| over [0,1] ====")
    degrees = list(range(1, 11))
    err_sampled, err_fitted = [], []
    for n in degrees:
        err_sampled.append(np.max(np.abs(bernstein_poly(coeffs_sampled(gamma, n), fine) - gamma(fine))))
        err_fitted.append(np.max(np.abs(bernstein_poly(coeffs_fitted(gamma, n), fine) - gamma(fine))))
    print("%-22s" % "n" + "".join("%8d" % n for n in degrees))
    print("%-22s" % "b_k = f(k/n)" + "".join("%8.4f" % e for e in err_sampled))
    print("%-22s" % "least-squares fit" + "".join("%8.4f" % e for e in err_fitted))

    n = 4
    b_s, b_f = coeffs_sampled(gamma, n), coeffs_fitted(gamma, n)
    print("n=4 coefficients, sampled: %s" % np.array2string(b_s, precision=3))
    print("n=4 coefficients, fitted:  %s" % np.array2string(b_f, precision=3))
    sc_means, sc_stds = [], []
    print("   %5s %9s %9s %9s %9s" % ("x", "x^0.45", "poly(fit)", "SC mean", "SC std"))
    for x in xs:
        vals = sc_bernstein(x, b_f, L, "independent", ntrials)
        sc_means.append(vals.mean())
        sc_stds.append(vals.std())
        print("   %5.2f %9.4f %9.4f %9.4f %9.5f"
              % (x, gamma(x), bernstein_poly(b_f, x)[0], vals.mean(), vals.std()))

    fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor=SURFACE)
    style_axes(ax)
    plot_line(ax, fine, gamma(fine), SERIES[0], "f(x) = x^0.45", marker=None)
    plot_line(ax, fine, bernstein_poly(b_s, fine), SERIES[1], "Bernstein n=4, b_k = f(k/n)", marker=None)
    plot_line(ax, fine, bernstein_poly(b_f, fine), SERIES[2], "Bernstein n=4, fitted b_k", marker=None)
    ax.errorbar(xs, sc_means, yerr=sc_stds, fmt="o", color=SERIES[3], markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5, capsize=3, linewidth=1.5,
                label="SC circuit, fitted b_k (mean ± std, L=%d)" % L)
    finish(fig, ax, os.path.join(OUT_DIR, "V2_gamma_correction.png"),
           "x", "output", "Gamma correction with a degree-4 Bernstein SC circuit")

    fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor=SURFACE)
    style_axes(ax)
    plot_line(ax, degrees, err_sampled, SERIES[0], "b_k = f(k/n)")
    plot_line(ax, degrees, err_fitted, SERIES[1], "least-squares fit, b_k in [0,1]")
    ax.set_yscale("log")
    ax.set_xticks(degrees)
    finish(fig, ax, os.path.join(OUT_DIR, "V2_approx_error_vs_degree.png"),
           "degree n", "max |polynomial − x^0.45| on [0,1]", "Bernstein approximation error vs. degree")

    # ---- B1: delayed copies of one stream vs. n independent copies vs. reused stream
    print("\n==== B1: copies of x -- independent vs. delayed (one RNG) vs. reused (L=%d, %d trials) ===="
          % (L, ntrials))
    modes = ["independent", "delayed", "reused"]
    print("gamma, n=4 fitted coefficients")
    print("   %5s %9s" % ("x", "poly") + "".join("  %-20s" % (m + " mean/std") for m in modes))
    results = {m: ([], []) for m in modes}
    for x in xs:
        exact = bernstein_poly(b_f, x)[0]
        row = "   %5.2f %9.4f" % (x, exact)
        for m in modes:
            vals = sc_bernstein(x, b_f, L, m, ntrials)
            results[m][0].append(vals.mean())
            results[m][1].append(vals.std())
            row += "  %9.4f / %8.5f" % (vals.mean(), vals.std())
        print(row)
    for m in modes:
        bias = np.max(np.abs(np.array(results[m][0]) - bernstein_poly(b_f, xs)))
        print("   %-12s max |mean - poly| = %.4f, mean std = %.5f" % (m, bias, np.mean(results[m][1])))
    # reused copies: count is only 0 or n, so the circuit computes b_0 (1-x) + b_n x (a straight line)
    print("   reused prediction b_0(1-x)+b_n x at x=0.5: %.4f" % (b_f[0] * 0.5 + b_f[-1] * 0.5))

    fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor=SURFACE)
    style_axes(ax)
    plot_line(ax, fine, bernstein_poly(b_f, fine), TEXT_SECONDARY, "target: Bernstein n=4 polynomial",
              marker=None, linestyle="--")
    # independent and delayed overlap almost exactly: use distinct marker shapes/sizes so both show
    for m, color, marker, size in zip(modes, SERIES, ["o", "s", "D"], [10, 5, 6]):
        plot_line(ax, xs, results[m][0], color, "%s copies" % m, marker=marker, markersize=size)
    finish(fig, ax, os.path.join(OUT_DIR, "B1_mean_by_copy_method.png"),
           "x", "SC output (mean of %d trials)" % ntrials, "Gamma circuit output by copy method (n=4)")

    # std vs degree n at x = 0.5: does the sliding-window correlation inflate the variance?
    ntrials_std = 5000
    print("\nstd of SC output vs degree n (gamma, fitted coefficients, x=0.5, L=%d, %d trials)"
          % (L, ntrials_std))
    x = 0.5
    deg_list = [2, 4, 6, 8, 12, 16]
    std_ind, std_del, std_theory, bias_del = [], [], [], []
    print("   %4s %10s %10s %10s %8s %12s" % ("n", "theory", "indep", "delayed", "ratio", "delayed bias"))
    for n in deg_list:
        b = coeffs_fitted(gamma, n)
        exact = bernstein_poly(b, x)[0]
        vi = sc_bernstein(x, b, L, "independent", ntrials_std)
        vd = sc_bernstein(x, b, L, "delayed", ntrials_std)
        std_theory.append(np.sqrt(exact * (1 - exact) / L))
        std_ind.append(vi.std())
        std_del.append(vd.std())
        bias_del.append(vd.mean() - exact)
        print("   %4d %10.5f %10.5f %10.5f %8.2f %+12.5f"
              % (n, std_theory[-1], std_ind[-1], std_del[-1], std_del[-1] / std_ind[-1], bias_del[-1]))

    fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor=SURFACE)
    style_axes(ax)
    plot_line(ax, deg_list, std_theory, TEXT_SECONDARY, "theory, independent bits: sqrt(f(1−f)/L)",
              marker=None, linestyle="--")
    plot_line(ax, deg_list, std_ind, SERIES[0], "independent copies (n RNGs)")
    plot_line(ax, deg_list, std_del, SERIES[1], "delayed copies (1 RNG)")
    ax.set_xticks(deg_list)
    ax.set_ylim(bottom=0)
    finish(fig, ax, os.path.join(OUT_DIR, "B1_std_vs_degree.png"),
           "degree n (number of x copies)", "std of SC output", "Output noise at x = 0.5, L = %d" % L)


if __name__ == "__main__":
    main()
