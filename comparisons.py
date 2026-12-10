import numpy as np
import matplotlib.pyplot as plt
from RPCholesky import (pivoted_cholesky, greedy_rule, uniform_rule,
                              rpcholesky_rule)
from smile_spiral import make_smile, make_spiral, gaussian_kernel_column

# Show which data points each method picks as pivots (landmarks), as in the
# side panels of the paper's Figure 1: data in gray, pivots as red stars.

RULES = {"Uniform": uniform_rule, "Greedy": greedy_rule, "RPCholesky": rpcholesky_rule}


def plot_pivots(X, sigma, k, title, filename, rng):
    get_col = gaussian_kernel_column(X, sigma)
    diag = np.ones(len(X))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharex=True, sharey=True,
                             layout="constrained")
    for ax, (name, rule) in zip(axes, RULES.items()):
        F, S, _ = pivoted_cholesky(get_col, diag, k, rule, rng)
        ax.scatter(X[:, 0], X[:, 1], s=1, c="lightgray")
        ax.scatter(X[S, 0], X[S, 1], s=40, marker="*", c="tab:red",
                   edgecolors="none", zorder=3)
        ax.set_title(name, fontsize=13, fontweight="bold")
        ax.set_aspect("equal")
    fig.suptitle(f"{title}: selected pivots (k = {k})", fontsize=15, fontweight="bold")
    fig.savefig(filename, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    rng = np.random.default_rng(510)
    k = 150
    for name, X, sigma in [("Smile", make_smile(rng), 2.0),
                           ("Spiral", make_spiral(rng), 1000.0)]:
        X = X[rng.permutation(len(X))]
        plot_pivots(X, sigma, k, name, f"{name.lower()}_pivots.png", rng)