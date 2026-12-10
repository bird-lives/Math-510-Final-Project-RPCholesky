import numpy as np
import matplotlib.pyplot as plt
from RPCholesky import (pivoted_cholesky, greedy_rule, uniform_rule,
                              rpcholesky_rule)


# ---------------------------------------------------------------------------
# Data sets (Section 2.4 of the paper)
# ---------------------------------------------------------------------------

def make_smile(rng, n_total=10_000):
    """Smile in [-10,10]^2, matching gallery.smile in the authors' repository:
      - two eyes: sqrt(N) = 100 points each, uniform in unit disks at (-4,4), (4,4)
      - mouth:    N/10 = 1000 points on the parabola y = x^2/16 - 5, x in [-5,5]
      - face:     the remaining 7800 points on the circle of radius 10"""
    n_eye = int(np.ceil(np.sqrt(n_total)))
    n_mouth = int(np.ceil(n_total / 10))
    n_face = n_total - 2 * n_eye - n_mouth

    def disk(center, m):                       # uniform points in a unit disk
        r = np.sqrt(rng.uniform(0, 1, m))
        a = rng.uniform(0, 2 * np.pi, m)
        return np.column_stack([center[0] + r * np.cos(a), center[1] + r * np.sin(a)])

    x = np.linspace(-5, 5, n_mouth)
    mouth = np.column_stack([x, x ** 2 / 16 - 5])
    theta = np.linspace(0, 2 * np.pi, n_face)
    face = np.column_stack([10 * np.cos(theta), 10 * np.sin(theta)])
    return np.vstack([disk((-4, 4), n_eye), disk((4, 4), n_eye), mouth, face])


def make_spiral(rng, n=10_000):
    """Logarithmic spiral (e^{0.2t} cos t, e^{0.2t} sin t), matching gallery.robspiral
    in the authors' repository: t = s^6 for s equally spaced in [0, 2], so t runs
    over [0, 64] but most points sit near the center, and the few points on the
    huge outer arms act as outliers (bandwidth 1000)."""
    t = np.linspace(0, 2, n) ** 6
    return np.column_stack([np.exp(0.2 * t) * np.cos(t), np.exp(0.2 * t) * np.sin(t)])


# ---------------------------------------------------------------------------
# Turning data into the inputs pivoted_cholesky needs
# ---------------------------------------------------------------------------

def gaussian_kernel_column(X, sigma):
    """Returns get_col(j) = column j of the Gaussian kernel matrix,
    A(i, j) = exp(-||x_i - x_j||^2 / (2 sigma^2)), computed on demand.
    The full N x N matrix is never formed."""
    def get_col(j):
        sq_dist = np.sum((X - X[j]) ** 2, axis=1)
        return np.exp(-sq_dist / (2 * sigma ** 2))
    return get_col


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

def run_experiment(X, sigma, k_max, rules, n_trials, rng):
    """For each rule and trial, run once to rank k_max and record the relative
    trace error at every k = 1..k_max. (Pivoted Cholesky builds F one column
    at a time, so its first k columns are exactly the rank-k run.)"""
    get_col = gaussian_kernel_column(X, sigma)
    diag = np.ones(len(X))               # Gaussian kernel: A(i, i) = 1
    trace_A = diag.sum()
    errors = {}
    for name, rule in rules.items():
        E = np.full((n_trials, k_max), np.nan)
        for t in range(n_trials):
            F, S, _ = pivoted_cholesky(get_col, diag, k_max, rule, rng)
            captured = np.cumsum(np.sum(F ** 2, axis=0))      # tr(A_hat) for each k
            E[t, :len(captured)] = (trace_A - captured) / trace_A
            E[t, len(captured):] = E[t, len(captured) - 1] if len(captured) else 1.0
        errors[name] = E
    return errors


COLORS = {"Uniform": "tab:orange", "Greedy": "tab:purple", "RPCholesky": "tab:green"}


def plot_errors(errors, title, filename):
    """Median relative trace error vs. k, with a shaded 20%-80% quantile band."""
    ks = np.arange(1, next(iter(errors.values())).shape[1] + 1)
    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    for name, E in errors.items():
        med = np.median(E, axis=0)
        lo, hi = np.quantile(E, [0.2, 0.8], axis=0)
        c = COLORS.get(name)
        ax.semilogy(ks, med, color=c, lw=2, label=name)
        ax.fill_between(ks, lo, hi, color=c, alpha=0.2, lw=0)
    ax.set_xlim(0, ks[-1])
    ax.set_xlabel("Approximation rank $k$", fontsize=11)
    ax.set_ylabel(r"Relative trace error  tr$(A-\hat{A})\,/\,$tr$(A)$", fontsize=11)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(frameon=False)
    fig.savefig(filename, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    rng = np.random.default_rng(510)
    rules = {"Uniform": uniform_rule, "Greedy": greedy_rule, "RPCholesky": rpcholesky_rule}
    n_trials = 100
    k_max = 150

    for name, X, sigma in [("Smile", make_smile(rng), 2.0),
                           ("Spiral", make_spiral(rng), 1000.0)]:
        X = X[rng.permutation(len(X))]          # shuffle so greedy's ties aren't ordered
        errors = run_experiment(X, sigma, k_max, rules, n_trials, rng)
        plot_errors(errors, name, f"{name.lower()}_errors.png")
        for rule_name, E in errors.items():
            print(f"{name:6s} {rule_name:10s} median error at k=150: {np.median(E[:, -1]):.2e}")
