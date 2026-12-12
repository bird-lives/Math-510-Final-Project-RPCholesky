"""
smile_spiral.py

The two synthetic experiments from Section 2.4 of the paper (Figure 1):
"Smile" and "Spiral". Each is designed to expose the weakness of one method:

  - Smile:  a few points (the eyes) sit apart from the rest. Uniform sampling
            rarely picks them, so it misses the eyes and its error stalls.
  - Spiral: most points are packed in the center, and a few lie far out on the
            spiral's arms (outliers). Greedy keeps picking those outliers and
            neglects the dense center.

RPCholesky is expected to do well on both.

This file also contains two helper functions that the other scripts import:
  - gaussian_kernel_column : turns a data set into the get_col function that
                             pivoted_cholesky needs
  - COLORS                 : the line color for each method, so every plot in
                             the project uses the same colors

Running this file ("python smile_spiral.py") produces
smile_errors.png and spiral_errors.png. It takes about a minute.
"""

import numpy as np
import matplotlib.pyplot as plt

from RPCholesky import pivoted_cholesky, greedy_rule, uniform_rule, rpcholesky_rule


# ===========================================================================
# DATA SETS
# Both generators reproduce the authors' own code (gallery.smile and
# gallery.robspiral in https://github.com/eepperly/Randomly-Pivoted-Cholesky),
# so our data matches the data behind the paper's Figure 1.
#
# Each returns an array X with one row per data point and two columns
# (the x and y coordinates).
# ===========================================================================

def make_smile(rng, n_total=10_000):
    """A smiley face in the square [-10, 10] x [-10, 10]:
      - two eyes:  sqrt(N) = 100 points each, spread uniformly over disks of
                   radius 1 centered at (-4, 4) and (4, 4)
      - mouth:     N/10 = 1000 points on the parabola y = x^2/16 - 5,
                   for x between -5 and 5
      - face:      the remaining 7800 points on the circle of radius 10
    The eyes hold only 200 of the 10,000 points (2%); that is what makes
    them easy for uniform sampling to miss."""

    # How many points go in each part. np.ceil rounds up, and int(...) turns
    # the result into a whole number.
    n_eye = int(np.ceil(np.sqrt(n_total)))              # 100 points per eye
    n_mouth = int(np.ceil(n_total / 10))                # 1000 points
    n_face = n_total - 2 * n_eye - n_mouth              # whatever is left: 7800

    def disk(center, m):
        """m random points spread uniformly over a disk of radius 1."""
        # Taking the square root of a uniform number for the radius spreads
        # the points evenly over the area. Without it, points would bunch up
        # near the center, because a ring near the edge has more area than a
        # ring near the middle.
        r = np.sqrt(rng.uniform(0, 1, m))
        angle = rng.uniform(0, 2 * np.pi, m)
        # Convert (radius, angle) to (x, y) and shift to the disk's center.
        # np.column_stack puts the x's and y's side by side as two columns.
        return np.column_stack([center[0] + r * np.cos(angle),
                                center[1] + r * np.sin(angle)])

    # Mouth: evenly spaced x values, and y from the parabola.
    x = np.linspace(-5, 5, n_mouth)
    mouth = np.column_stack([x, x ** 2 / 16 - 5])

    # Face: evenly spaced angles around a circle of radius 10.
    theta = np.linspace(0, 2 * np.pi, n_face)
    face = np.column_stack([10 * np.cos(theta), 10 * np.sin(theta)])

    # np.vstack stacks the four pieces on top of each other into one array.
    return np.vstack([disk((-4, 4), n_eye), disk((4, 4), n_eye), mouth, face])


def make_spiral(rng, n=10_000):
    """A logarithmic spiral: the points (e^(0.2 t) cos t, e^(0.2 t) sin t).

    The t values are t = s^6 for s evenly spaced between 0 and 2, so t runs
    from 0 to 64 but is bunched up near 0. Raising s to the 6th power keeps
    most t values small: half the points have s < 1, so t < 1. As a result,
    most points sit near the center, while a few points on the huge outer arms
    (out to distance e^(12.8), about 360,000) act as outliers.

    rng is not used (the spiral is not random); it is accepted only so that
    make_smile and make_spiral can be called the same way."""
    s = np.linspace(0, 2, n)
    t = s ** 6
    radius = np.exp(0.2 * t)
    return np.column_stack([radius * np.cos(t), radius * np.sin(t)])


# ===========================================================================
# FROM DATA TO KERNEL MATRIX COLUMNS
# ===========================================================================

def gaussian_kernel_column(X, sigma):
    """Returns a FUNCTION get_col, where get_col(j) is column j of the
    Gaussian kernel matrix

        A(i, j) = exp( -||x_i - x_j||^2 / (2 sigma^2) ).

    A(i, j) measures how similar points i and j are: 1 when they are the
    same point, close to 0 when they are much farther apart than sigma.

    Why return a function instead of the matrix? For N = 10,000 points the
    full matrix has 100 million entries. pivoted_cholesky only ever needs
    about k of its columns, so we compute a column only when it is asked for.

    (A function defined inside another function, like get_col here, can still
    use X and sigma after gaussian_kernel_column has finished. Python keeps
    them attached to get_col. This is called a "closure".)"""

    def get_col(j):
        # X - X[j] subtracts point j from every point (one row per point).
        # Squaring and summing across each row gives the squared distance
        # from every point to point j.
        sq_dist = np.sum((X - X[j]) ** 2, axis=1)
        return np.exp(-sq_dist / (2 * sigma ** 2))

    return get_col


# ===========================================================================
# THE EXPERIMENT
# ===========================================================================

def run_experiment(X, sigma, k_max, rules, n_trials, rng):
    """Run every pivot rule n_trials times on the data X, and record the
    relative trace error at every rank k = 1, 2, ..., k_max.

    Shortcut: pivoted Cholesky builds F one column at a time, so the first k
    columns of a rank-k_max run are exactly what a rank-k run would produce.
    So ONE run per trial gives the error at every k; we don't need a separate
    run for each k.

    Returns a dictionary: errors["Uniform"], errors["Greedy"], ... are arrays
    of shape (n_trials, k_max), where entry [t, k-1] is the error of trial t
    at rank k. (Python counts from 0, so rank k is stored in column k-1.)"""

    get_col = gaussian_kernel_column(X, sigma)
    diag = np.ones(len(X))               # Gaussian kernel: A(i, i) = exp(0) = 1
    trace_A = diag.sum()                 # tr(A) = N

    errors = {}
    for name, rule in rules.items():                 # e.g. name = "Greedy"
        E = np.empty((n_trials, k_max))              # one row per trial
        for t in range(n_trials):
            F, S, _ = pivoted_cholesky(get_col, diag, k_max, rule, rng)

            # tr(A_hat) using only the first k columns of F is the sum of the
            # squares of those columns. np.sum(F ** 2, axis=0) gives the
            # squared length of each column; np.cumsum turns that into running
            # totals, so captured[k-1] = tr(A_hat) at rank k.
            captured = np.cumsum(np.sum(F ** 2, axis=0))

            # Relative trace error at every rank at once.
            E[t] = (trace_A - captured) / trace_A
        errors[name] = E
    return errors


# The same color for each method in every plot of the project.
COLORS = {"Uniform": "tab:orange", "Greedy": "tab:purple", "RPCholesky": "tab:green"}


def plot_errors(errors, title, filename):
    """Plot the median error against k for each method, with a shaded band
    from the 20th to the 80th percentile of the trials (the middle 60% of
    runs), and save the figure.

    Why the median? A few unusually good or bad runs pull the mean around,
    while the median shows the typical run. The band shows how much the runs
    vary: a narrow band means a single run is reliable. The paper's Figure 1
    plots the same quantities."""

    # The ranks 1, 2, ..., k_max for the x-axis. next(iter(errors.values()))
    # just grabs the first array in the dictionary to read off k_max.
    k_max = next(iter(errors.values())).shape[1]
    ks = np.arange(1, k_max + 1)

    # layout="constrained" spaces out the labels so nothing overlaps.
    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")

    for name, E in errors.items():
        # axis=0 means "across trials", giving one value per rank k.
        median = np.median(E, axis=0)
        low, high = np.quantile(E, [0.2, 0.8], axis=0)
        color = COLORS.get(name)

        # semilogy: logarithmic y-axis, because the errors span many powers
        # of ten (from 1 down to about 1e-11 on the Smile).
        ax.semilogy(ks, median, color=color, lw=2, label=name)
        ax.fill_between(ks, low, high, color=color, alpha=0.2, lw=0)

    ax.set_xlim(0, k_max)
    ax.set_xlabel("Approximation rank $k$", fontsize=11)
    # Text between $...$ is drawn as math, like in LaTeX.
    ax.set_ylabel(r"Relative trace error  tr$(A-\hat{A})\,/\,$tr$(A)$", fontsize=11)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(frameon=False)

    fig.savefig(filename, dpi=200)       # dpi=200 keeps the image sharp in the report
    plt.close(fig)                       # free the memory used by the figure


# ===========================================================================
# MAIN: runs only when this file is run directly, not when it is imported.
# ===========================================================================
if __name__ == "__main__":

    # A fixed seed makes every run produce the same data, pivots and plots.
    # (510 is just the course number; any fixed number works.)
    rng = np.random.default_rng(510)

    rules = {"Uniform": uniform_rule, "Greedy": greedy_rule, "RPCholesky": rpcholesky_rule}
    n_trials = 100
    k_max = 150

    # Each entry: (name, data, kernel bandwidth sigma). The bandwidths are the
    # paper's: sigma = 2 for the Smile and 1000 for the Spiral.
    experiments = [("Smile", make_smile(rng), 2.0),
                   ("Spiral", make_spiral(rng), 1000.0)]

    for name, X, sigma in experiments:
        # Shuffle the order of the points. The data comes out in a fixed order
        # (e.g. both eyes first for the Smile). Greedy breaks ties by taking
        # the first index, so without shuffling its first pivot would always be
        # the first point in the file.
        X = X[rng.permutation(len(X))]

        errors = run_experiment(X, sigma, k_max, rules, n_trials, rng)
        plot_errors(errors, name, f"{name.lower()}_errors.png")

        # Print the median error at the largest rank, for the report.
        # E[:, -1] is the last column: the error of every trial at k = k_max.
        for rule_name, E in errors.items():
            print(f"{name:6s} {rule_name:10s} median error at k={k_max}: "
                  f"{np.median(E[:, -1]):.2e}")