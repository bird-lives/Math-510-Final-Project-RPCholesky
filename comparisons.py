"""
comparisons.py

Shows WHERE each method puts its pivots (the data points it chooses as
landmarks) on the Smile and Spiral data sets, like the side panels of the
paper's Figure 1: all data points in gray, chosen pivots as red stars.

The error curves from smile_spiral.py say HOW WELL each method does; these
pictures show WHY:
  - Smile:  uniform almost never lands a pivot on the two small eyes.
  - Spiral: greedy spends its pivots on the far-out arms (outliers), while
            uniform puts nearly all of its pivots in the dense center.

Running this file ("python comparisons.py") produces smile_pivots.png and
spiral_pivots.png. It takes a few seconds.
"""

import numpy as np
import matplotlib.pyplot as plt

from RPCholesky import pivoted_cholesky, greedy_rule, uniform_rule, rpcholesky_rule
from smile_spiral import make_smile, make_spiral, gaussian_kernel_column


# The three methods, in the order their panels appear left to right.
RULES = {"Uniform": uniform_rule, "Greedy": greedy_rule, "RPCholesky": rpcholesky_rule}


def plot_pivots(X, sigma, k, title, filename, rng):
    """Run each method once with k pivots on the data X and draw a row of three
    panels (one per method) showing the data and the chosen pivots.

    This is a single run per method, so a random method can look a little
    different from run to run (for example, RPCholesky occasionally misses one
    of the Smile's eyes at small k). The error curves, which use 100 trials,
    are the fair comparison; these panels are for intuition."""

    # Kernel columns on demand (see smile_spiral.py); the Gaussian kernel's
    # diagonal is all 1's.
    get_col = gaussian_kernel_column(X, sigma)
    diag = np.ones(len(X))

    # One row of three panels. sharex/sharey give all panels the same axis
    # ranges, so they can be compared directly.
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharex=True, sharey=True,
                             layout="constrained")

    # zip pairs each panel with one method: the first panel with "Uniform", etc.
    for ax, (name, rule) in zip(axes, RULES.items()):

        # We only need the pivot list S here, not the factor F or the entry
        # count, so those two outputs are stored in throwaway variables (_).
        _, S, _ = pivoted_cholesky(get_col, diag, k, rule, rng)

        # All data points: tiny gray dots. X[:, 0] are the x coordinates and
        # X[:, 1] the y coordinates.
        ax.scatter(X[:, 0], X[:, 1], s=1, c="lightgray")

        # The chosen pivots: red stars. X[S, 0] picks out the x coordinates of
        # just the pivot points. zorder=3 draws the stars on top of the dots.
        ax.scatter(X[S, 0], X[S, 1], s=40, marker="*", c="tab:red",
                   edgecolors="none", zorder=3)

        ax.set_title(name, fontsize=13, fontweight="bold")
        ax.set_aspect("equal")           # keep circles round: same scale on both axes

    fig.suptitle(f"{title}: selected pivots (k = {k})", fontsize=15, fontweight="bold")
    fig.savefig(filename, dpi=200)
    plt.close(fig)


# ===========================================================================
# MAIN: runs only when this file is run directly, not when it is imported.
# ===========================================================================
if __name__ == "__main__":

    # Same seed and same setup as smile_spiral.py, so the data matches.
    rng = np.random.default_rng(510)

    # k = 150 pivots, the largest rank in our error curves. (The paper's
    # Figure 1 uses k = 40; we chose 150 so that a single run reflects the
    # typical behavior of each method rather than an unlucky draw.)
    k = 150

    # Each entry: (name, data, kernel bandwidth sigma), as in smile_spiral.py.
    experiments = [("Smile", make_smile(rng), 2.0),
                   ("Spiral", make_spiral(rng), 1000.0)]

    for name, X, sigma in experiments:
        # Shuffle the points so greedy's tie-breaking doesn't depend on the
        # order the data was generated in (see smile_spiral.py).
        X = X[rng.permutation(len(X))]
        plot_pivots(X, sigma, k, name, f"{name.lower()}_pivots.png", rng)