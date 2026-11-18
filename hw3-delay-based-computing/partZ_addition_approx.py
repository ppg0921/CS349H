import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution

OUT_DIR = "partZ_results"
# x'+y'=0, so the inputs are (a', b') = (-x', x')
XS = np.linspace(0, 2, 2001)
# the approximation depends only on a'-b', so check both input orders
XS_CHECK = np.linspace(-3, 3, 6001)


def nlae_exact(a, b):
    # log-domain addition: z' = -ln(e^{-a'} + e^{-b'})
    return -np.logaddexp(-a, -b)


def nlae_approx(a, b, C, D):
    # z' ~= min(a', b', max(a'-C_i, b'-D_i), max(a'-D_i, b'-C_i))
    # the mirrored terms make the approximation symmetric in a' and b'
    terms = [a, b]
    for c, d in zip(C, D):
        terms.append(np.maximum(a - c, b - d))
        terms.append(np.maximum(a - d, b - c))
    return np.min(terms, axis=0)


def max_error(params, xs):
    n = len(params) // 2
    C, D = params[:n], params[n:]
    return np.max(np.abs(nlae_approx(-xs, xs, C, D) - nlae_exact(-xs, xs)))


def fit(n):
    bounds = [(0, 1)] * n + [(-1, 3)] * n
    res = differential_evolution(max_error, bounds, args=(XS,), seed=0, tol=1e-10,
                                 maxiter=3000, polish=False)
    return res.x[:n], res.x[n:]


def to_delays(C, D):
    # delay gates cannot make a pulse earlier, so shift every term by K:
    # z'+K ~= min(a'+K, b'+K, max(a'+E_i, b'+F_i), max(a'+F_i, b'+E_i))
    K = max(np.max(C), np.max(D), 0)
    return K, K - C, K - D


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    fig, (ax, ax_err) = plt.subplots(2, 1, sharex=True, figsize=(7, 6),
                                     gridspec_kw={"height_ratios": [3, 1.3]})
    exact = nlae_exact(-XS, XS)
    ax.plot(XS, exact, linewidth=2.5, label=r"$-\ln(e^{x'}+e^{-x'})$ = nLAE$(-x', x')$")
    ax.plot(XS, np.minimum(-XS, XS), "--", color="grey", linewidth=1,
            label=r"$\min(-x', x')$ (no correction terms)")

    for n in [1, 2, 4]:
        C, D = fit(n)
        order = np.argsort(-C)
        C, D = C[order], D[order]
        approx = nlae_approx(-XS, XS, C, D)
        err = max_error(np.concatenate([C, D]), XS_CHECK)
        K, E, F = to_delays(C, D)

        print("n = %d term pair(s): max |error| = %.4f (checked over x' in [-3, 3])" % (n, err))
        print("   C = %s" % np.round(C, 4))
        print("   D = %s" % np.round(D, 4))
        print("   delay form: K = %.4f, E = %s, F = %s" % (K, np.round(E, 4), np.round(F, 4)))

        line, = ax.plot(XS, approx, linewidth=1.2, label="%d term-pair approximation" % n)
        ax_err.plot(XS, approx - exact, linewidth=1.2, color=line.get_color(),
                    label="n = %d (max %.3f)" % (n, err))

    print("   no correction: max |error| = %.4f" % np.log(2))
    ax.set_ylabel("z'")
    ax.grid(linestyle=":")
    ax.legend()
    ax_err.axhline(0, color="k", linewidth=0.8)
    ax_err.set_xlabel("x'")
    ax_err.set_ylabel("approx - exact")
    ax_err.grid(linestyle=":")
    ax_err.legend(fontsize=8)
    plt.xlim(0, 2)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "nLAE_approximation.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    print("saved %s" % path)
