"""
real_data.py

Runs the three pivot rules (uniform, greedy, RPCholesky) on three real data
sets, Letter, MagicTelescope and MNIST, and records for each method:
  - the relative trace error at every rank k = 1, ..., 1000,
  - the runtime,
  - the number of kernel-matrix entries evaluated (our cost measure).

THE SETUP follows the paper's Table 1 (the authors' experiments/many_matrices.py):
  - standardize every feature (shift to mean 0, scale to variance 1)
  - use N = 10,000 data points
  - Gaussian kernel with bandwidth sigma = sqrt(d), d = number of features
  - rank k = 1000, median over 10 independent trials
  - "Optimal" = the best possible rank-k error, from the exact eigenvalues

HOW THE 10,000 POINTS ARE CHOSEN
  - MNIST: exactly as the authors did it (the 60,000 training images, then the
    first 10,000 of them), so our MNIST numbers can be checked against Table 1.
  - Letter, MagicTelescope (not in the paper): a random 10,000 points.
    MagicTelescope's rows are sorted by class, so "the first 10,000" would
    contain only one class.

USAGE
  python real_data.py                     full run, about 30 minutes; the first
                                          run downloads the data from OpenML
  python real_data.py --no-optimal        skip the eigenvalue computation
                                          (about 2 minutes per data set)
  python real_data.py --datasets Letter   rerun only the named data sets; saved
                                          results for the others are kept
  python real_data.py --smoke             3-second offline test on a small data
                                          set bundled with scikit-learn; prints
                                          a table and saves nothing

OUTPUTS (in the results/ folder)
  real_data_summary.md       tables ready to paste into the report
  real_data_results.json     every trial's raw numbers
  <dataset>_errors.png       error vs. k, median with a 20%-80% band
"""

import argparse          # reads the command-line options (--smoke, etc.)
import json              # saves and loads results as a text file
import os                # creates folders and checks whether files exist
import time              # measures runtimes

import numpy as np
from sklearn.datasets import fetch_openml, load_digits
from sklearn.preprocessing import StandardScaler

from RPCholesky import pivoted_cholesky, greedy_rule, uniform_rule, rpcholesky_rule
from smile_spiral import gaussian_kernel_column, plot_errors


# ===========================================================================
# SETTINGS
# ===========================================================================

RULES = {"Uniform": uniform_rule, "Greedy": greedy_rule, "RPCholesky": rpcholesky_rule}

# For each data set: its id number on OpenML (www.openml.org, where the data
# is downloaded from) and how to choose the 10,000 points.
DATASETS = {
    "Letter":         {"openml_id": 6,    "subsample": "random"},
    "MagicTelescope": {"openml_id": 1120, "subsample": "random"},
    "MNIST":          {"openml_id": 554,  "subsample": "first", "n_train": 60_000},
}

# The paper's Table 1 values for MNIST (rank-1000 relative trace error,
# median of 10 trials), to compare against our results.
PAPER_TABLE1 = {"MNIST": {"Uniform": 1.21e-1, "Greedy": 1.67e-1,
                          "RPCholesky": 1.06e-1, "Optimal": 5.83e-2}}

JSON_PATH = "results/real_data_results.json"
SUMMARY_PATH = "results/real_data_summary.md"


# ===========================================================================
# DATA
# ===========================================================================

def load_dataset(name, n, rng):
    """Download (or load from cache) one data set and return its standardized
    data matrix X: one row per data point, one column per feature."""

    # The --smoke test uses scikit-learn's small built-in digits data set
    # (1797 images of 8x8 pixels), which needs no download.
    if name == "Digits":
        X = load_digits().data.astype(float)
        return StandardScaler().fit_transform(X)[:n]

    info = DATASETS[name]

    # fetch_openml downloads the data the first time and saves a copy on your
    # computer (by default in a folder called scikit_learn_data in your home
    # folder), so later runs are fast.
    raw = fetch_openml(data_id=info["openml_id"], as_frame=False, parser="auto")

    # raw.data holds the features; the labels (raw.target) are not needed,
    # because we only approximate the kernel matrix and do no classification.
    X = np.asarray(raw.data, dtype=float)

    # StandardScaler shifts every feature (column) to mean 0 and scales it to
    # variance 1. Without this, a feature measured in large units would
    # dominate the distances, and so the kernel. A feature that is constant
    # (all pixels at the edge of MNIST images are 0) just becomes all 0's.

    if info["subsample"] == "first":
        # MNIST, the authors' way: keep the 60,000 training images, standardize
        # using those, then take the first 10,000.
        X = X[:info["n_train"]]
        X = StandardScaler().fit_transform(X)
        return X[:n]

    # Letter and MagicTelescope: standardize, then pick n points at random
    # (replace=False means no point is picked twice).
    X = StandardScaler().fit_transform(X)
    idx = rng.choice(len(X), size=min(n, len(X)), replace=False)
    return X[idx]


def optimal_error(X, sigma, k):
    """The best possible rank-k relative trace error for this kernel matrix.

    The best rank-k approximation of a psd matrix keeps its k largest
    eigenvalues (from the eigendecomposition), so its trace error is the sum of
    the remaining eigenvalues. Dividing by the sum of all eigenvalues (= tr A)
    makes it relative. This is the eta in Theorem 2.3 of the paper.

    Unlike everything else in the project, this needs the FULL N x N matrix
    (about 800 MB for N = 10,000) and a full eigenvalue computation (a couple
    of minutes). It is only a reference point; no practical method could
    afford it for large N."""

    # All pairwise squared distances at once, using
    #     ||x_i - x_j||^2 = ||x_i||^2 + ||x_j||^2 - 2 x_i . x_j
    # Rounding can make a distance that should be 0 come out slightly
    # negative, so np.maximum(..., 0) clips it back to 0.
    sq = np.sum(X ** 2, axis=1)
    sq_dist = np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)
    A = np.exp(-sq_dist / (2 * sigma ** 2))

    # eigvalsh computes the eigenvalues of a symmetric matrix (smallest first);
    # [::-1] reverses them so the largest come first.
    eigenvalues = np.linalg.eigvalsh(A)[::-1]
    return eigenvalues[k:].sum() / eigenvalues.sum()


# ===========================================================================
# THE EXPERIMENT
# ===========================================================================

def run_dataset(X, k, n_trials, rng):
    """Run every pivot rule n_trials times on the data X, each run to rank k.

    Returns (results, sigma), where results[method] is a dictionary with
      "errors"  : array (n_trials, k); entry [t, k-1] = error of trial t at rank k
      "times"   : the runtime of each trial, in seconds
      "entries" : the number of kernel entries each trial evaluated"""

    # Bandwidth sigma = sqrt(d), as in the paper. X.shape[1] is the number of
    # columns of X, i.e. the number of features d.
    sigma = np.sqrt(X.shape[1])
    get_col = gaussian_kernel_column(X, sigma)
    diag = np.ones(len(X))               # Gaussian kernel: A(i, i) = 1
    trace_A = diag.sum()

    results = {}
    for name, rule in RULES.items():
        E = np.empty((n_trials, k))
        times = []
        entries = []

        for t in range(n_trials):
            # time.perf_counter() is a stopwatch: the difference between two
            # readings is the time elapsed, in seconds.
            start = time.perf_counter()
            F, S, n_entries = pivoted_cholesky(get_col, diag, k, rule, rng)
            times.append(time.perf_counter() - start)
            entries.append(n_entries)

            # Error at every rank from this one run (as in smile_spiral.py):
            # captured[k-1] = tr(A_hat) using the first k columns of F.
            captured = np.cumsum(np.sum(F ** 2, axis=0))
            E[t] = (trace_A - captured) / trace_A

            # Progress report, since the full run takes a while.
            print(f"    {name:10s} trial {t + 1:2d}/{n_trials}: "
                  f"error {E[t, -1]:.3e}, {times[-1]:.1f} s")

        results[name] = {"errors": E, "times": np.array(times), "entries": np.array(entries)}
    return results, sigma


# ===========================================================================
# SUMMARY TABLES
# ===========================================================================

def write_summary(all_results, k, n_trials, path=None):
    """Build three markdown tables from the results, print them, and (if a
    path is given) save them to that file:
      1. error at rank k: median and 20%-80% range for each method, plus Optimal
      2. runtime and number of entries evaluated
      3. our MNIST numbers next to the paper's Table 1"""

    # ---- Table 1: errors at rank k ----
    lines = [f"# Real-data results (rank k = {k}, {n_trials} trials)",
             "",
             f"## Relative trace error at k = {k} (median, with 20%-80% range)",
             "",
             "| Dataset | d | sigma | Uniform | Greedy | RPCholesky | Optimal |",
             "|---|---|---|---|---|---|---|"]

    for dataset, r in all_results.items():
        cells = []
        for method in RULES:
            final_errors = r["methods"][method]["errors"][:, -1]   # every trial, at rank k
            low, high = np.quantile(final_errors, [0.2, 0.8])
            # :.2e prints a number in scientific notation with 2 decimals, e.g. 4.86e-03
            cells.append(f"{np.median(final_errors):.2e} [{low:.2e}, {high:.2e}]")

        if r["optimal"] is None:                                    # --no-optimal was used
            optimal = "not computed"
        else:
            optimal = f"{r['optimal']:.2e}"

        lines.append(f"| {dataset} | {r['d']} | {r['sigma']:.2f} | "
                     + " | ".join(cells) + f" | {optimal} |")

    # ---- Table 2: cost ----
    lines += ["",
              "## Runtime and entry evaluations (median over trials)",
              "",
              "| Dataset | Method | Runtime (s) | Entries evaluated | Entries / N^2 |",
              "|---|---|---|---|---|"]

    for dataset, r in all_results.items():
        for method in RULES:
            runtime = np.median(r["methods"][method]["times"])
            n_entries = int(np.median(r["methods"][method]["entries"]))
            # Entries / N^2 = the fraction of the full matrix that was evaluated.
            # (:, adds thousands separators, e.g. 10,010,000.)
            lines.append(f"| {dataset} | {method} | {runtime:.2f} | {n_entries:,} | "
                         f"{n_entries / r['N'] ** 2:.4f} |")

    # ---- Table 3: comparison with the paper ----
    lines += ["",
              "## Comparison with the paper's Table 1",
              "",
              "| Dataset | Method | Ours | Paper |",
              "|---|---|---|---|"]

    for dataset, paper_values in PAPER_TABLE1.items():
        if dataset not in all_results:                              # e.g. MNIST was not run
            continue
        for method, paper_value in paper_values.items():
            if method == "Optimal":
                ours = all_results[dataset]["optimal"]
            else:
                ours = np.median(all_results[dataset]["methods"][method]["errors"][:, -1])

            if ours is None:
                ours_text = "not computed"
            else:
                ours_text = f"{ours:.2e}"
            lines.append(f"| {dataset} | {method} | {ours_text} | {paper_value:.2e} |")

    # Join the lines with line breaks into one block of text.
    text = "\n".join(lines) + "\n"
    print(text)
    if path is not None:
        with open(path, "w") as f:
            f.write(text)


# ===========================================================================
# SAVING AND LOADING RESULTS
# JSON files can only store plain Python lists, not numpy arrays, so arrays
# are converted with .tolist() when saving and back with np.array when loading.
# ===========================================================================

def save_results(all_results, path):
    """Save all results to a JSON file."""
    to_save = {}
    for dataset, r in all_results.items():
        methods = {}
        for method, m in r["methods"].items():
            methods[method] = {"errors": m["errors"].tolist(),
                               "times": m["times"].tolist(),
                               "entries": m["entries"].tolist()}
        to_save[dataset] = {"N": r["N"], "d": r["d"], "sigma": r["sigma"],
                            "optimal": r["optimal"], "methods": methods}
    with open(path, "w") as f:
        json.dump(to_save, f)


def load_previous_results(path, skip):
    """Load saved results from an earlier run, except for the data sets in
    `skip` (the ones about to be rerun). Returns {} if there is no saved file."""
    previous = {}
    if not os.path.exists(path):
        return previous

    with open(path) as f:
        saved = json.load(f)

    for dataset, r in saved.items():
        if dataset in DATASETS and dataset not in skip:
            for method, m in r["methods"].items():
                r["methods"][method] = {"errors": np.array(m["errors"]),
                                        "times": np.array(m["times"]),
                                        "entries": np.array(m["entries"])}
            previous[dataset] = r
    return previous


# ===========================================================================
# MAIN: runs only when this file is run directly, not when it is imported.
# ===========================================================================
if __name__ == "__main__":

    # ---- Read the command-line options ----
    # For example, "python real_data.py --datasets Letter MNIST" sets
    # args.datasets = ["Letter", "MNIST"]; options not given are False / None.
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-optimal", action="store_true",
                        help="skip the exact eigenvalue computation")
    parser.add_argument("--smoke", action="store_true",
                        help="quick offline test on sklearn's digits data; saves nothing")
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS),
                        help="run only these data sets (default: all)")
    args = parser.parse_args()

    rng = np.random.default_rng(510)             # fixed seed: reproducible results
    os.makedirs("results", exist_ok=True)        # create results/ if it doesn't exist

    # ---- What to run ----
    if args.smoke:
        names, N, k, n_trials = ["Digits"], 1797, 100, 3
    else:
        names = args.datasets or list(DATASETS)   # all data sets unless --datasets is given
        N, k, n_trials = 10_000, 1000, 10

    # When rerunning only some data sets, keep the saved results for the rest,
    # so the summary still covers all three.
    all_results = {}
    if not args.smoke:
        all_results = load_previous_results(JSON_PATH, skip=names)

    # ---- Run each data set ----
    for name in names:
        print(f"\n=== {name} ===")
        X = load_dataset(name, N, rng)
        print(f"  N = {X.shape[0]}, d = {X.shape[1]}")

        results, sigma = run_dataset(X, k, n_trials, rng)

        optimal = None
        if not args.no_optimal:
            print("  computing optimal rank-k error (eigenvalues)...")
            optimal = optimal_error(X, sigma, k)

        all_results[name] = {"N": X.shape[0], "d": X.shape[1], "sigma": sigma,
                             "optimal": optimal, "methods": results}

        # Error-vs-k plot, drawn by the same function as the Smile and Spiral
        # plots (from smile_spiral.py), so all the figures match. It needs
        # {method: errors array}, so we pull the errors out of the results.
        if not args.smoke:
            errors_only = {method: r["errors"] for method, r in results.items()}
            plot_errors(errors_only, name, f"results/{name.lower()}_errors.png")

    # ---- Summary tables and saved results ----
    if args.smoke:
        # The test only prints its table, so it can never overwrite real results.
        write_summary(all_results, k, n_trials)
    else:
        # List the data sets in a fixed order (Letter, MagicTelescope, MNIST),
        # whichever order they were run or loaded in.
        all_results = {d: all_results[d] for d in DATASETS if d in all_results}
        write_summary(all_results, k, n_trials, SUMMARY_PATH)
        save_results(all_results, JSON_PATH)