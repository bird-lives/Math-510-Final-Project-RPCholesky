"""
Real-data experiments: Letter, MagicTelescope, MNIST.

Setup follows the paper's Table 1 (authors' experiments/many_matrices.py):
  - standardize every feature (StandardScaler; constant features stay 0)
  - use N = 10,000 points
  - Gaussian kernel with bandwidth sigma = sqrt(d), d = number of features
  - rank k = 1000, median over 10 independent trials

Subsampling:
  - MNIST: exactly like the authors -- the 60,000 training images, then the
    first 10,000 of them -- so our numbers can be compared with Table 1.
  - Letter, MagicTelescope (not in the paper): a random 10,000 points, because
    MagicTelescope's rows are sorted by class and "the first 10,000" would
    contain only one class.

Usage:
  python real_data.py               # full run (downloads data from OpenML once)
  python real_data.py --no-optimal  # skip the exact eigenvalue computation
  python real_data.py --smoke       # quick offline check on sklearn's digits
  python real_data.py --datasets Letter   # rerun only some data sets; results for
                                          # the others are kept from the last run

Outputs (in results/):
  real_data_results.json    every trial's errors, runtimes, entry counts
  real_data_summary.md      tables ready to paste into the report
  <dataset>_errors.png      error vs k, median with 20-80% band
"""
import argparse
import json
import os
import time

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml, load_digits
from sklearn.preprocessing import StandardScaler

from RPCholesky import (pivoted_cholesky, greedy_rule, uniform_rule,
                              rpcholesky_rule)
from smile_spiral import gaussian_kernel_column, COLORS

RULES = {"Uniform": uniform_rule, "Greedy": greedy_rule, "RPCholesky": rpcholesky_rule}

# OpenML ids, and how to pick the 10,000 points
DATASETS = {
    "Letter":         {"openml_id": 6,    "subsample": "random"},
    "MagicTelescope": {"openml_id": 1120, "subsample": "random"},
    "MNIST":          {"openml_id": 554,  "subsample": "first", "n_train": 60_000},
}

# The paper's Table 1 (rank-1000 relative trace error, median of 10 trials)
PAPER_TABLE1 = {"MNIST": {"Uniform": 1.21e-1, "Greedy": 1.67e-1,
                          "RPCholesky": 1.06e-1, "Optimal": 5.83e-2}}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_dataset(name, n, rng):
    """Return the standardized N x d data matrix X used to build the kernel."""
    if name == "Digits":                                  # offline smoke test only
        X = load_digits().data.astype(float)
        return StandardScaler().fit_transform(X)[:n]

    info = DATASETS[name]
    raw = fetch_openml(data_id=info["openml_id"], as_frame=False, parser="auto")
    X = np.asarray(raw.data, dtype=float)                 # features only, labels dropped

    if info["subsample"] == "first":                      # MNIST: authors' protocol
        X = X[:info["n_train"]]
        X = StandardScaler().fit_transform(X)
        return X[:n]

    X = StandardScaler().fit_transform(X)                 # random 10,000 points
    idx = rng.choice(len(X), size=min(n, len(X)), replace=False)
    return X[idx]


def optimal_error(X, sigma, k):
    """Best possible rank-k relative trace error, sum of eigenvalues past k
    divided by the sum of all eigenvalues. Forms the full N x N matrix
    (about 800 MB for N = 10,000) and takes a few minutes."""
    sq = np.sum(X ** 2, axis=1)
    A = np.exp(-np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0) / (2 * sigma ** 2))
    evals = np.linalg.eigvalsh(A)[::-1]                   # largest first
    return evals[k:].sum() / evals.sum()


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

def run_dataset(X, k, n_trials, rng):
    """For each method: errors at every rank 1..k, runtime, and entry count,
    for n_trials independent runs."""
    sigma = np.sqrt(X.shape[1])
    get_col = gaussian_kernel_column(X, sigma)
    diag = np.ones(len(X))
    out = {}
    for name, rule in RULES.items():
        E = np.empty((n_trials, k))
        times, entries = [], []
        for t in range(n_trials):
            start = time.perf_counter()
            F, S, n_entries = pivoted_cholesky(get_col, diag, k, rule, rng)
            times.append(time.perf_counter() - start)
            entries.append(n_entries)
            captured = np.cumsum(np.sum(F ** 2, axis=0))           # tr(A_hat) at each rank
            err = (diag.sum() - captured) / diag.sum()
            E[t, :len(err)] = err
            E[t, len(err):] = err[-1]                              # stopped early (rank < k)
            print(f"    {name:10s} trial {t + 1:2d}/{n_trials}: "
                  f"error {err[-1]:.3e}, {times[-1]:.1f} s")
        out[name] = {"errors": E, "times": np.array(times), "entries": np.array(entries)}
    return out, sigma


def plot_dataset(res, title, filename):
    k = next(iter(res.values()))["errors"].shape[1]
    ks = np.arange(1, k + 1)
    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    for name, r in res.items():
        med = np.median(r["errors"], axis=0)
        lo, hi = np.quantile(r["errors"], [0.2, 0.8], axis=0)
        ax.semilogy(ks, med, color=COLORS[name], lw=2, label=name)
        ax.fill_between(ks, lo, hi, color=COLORS[name], alpha=0.2, lw=0)
    ax.set_xlim(0, k)
    ax.set_xlabel("Approximation rank $k$", fontsize=11)
    ax.set_ylabel(r"Relative trace error  tr$(A-\hat{A})\,/\,$tr$(A)$", fontsize=11)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(frameon=False)
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def write_summary(all_results, k, n_trials, path):
    lines = [f"# Real-data results (rank k = {k}, {n_trials} trials)", "",
             "## Relative trace error at k = %d (median, with 20%%-80%% range)" % k, "",
             "| Dataset | d | sigma | Uniform | Greedy | RPCholesky | Optimal |",
             "|---|---|---|---|---|---|---|"]
    for ds, r in all_results.items():
        cells = []
        for m in RULES:
            e = r["methods"][m]["errors"][:, -1]
            lo, hi = np.quantile(e, [0.2, 0.8])
            cells.append(f"{np.median(e):.2e} [{lo:.2e}, {hi:.2e}]")
        opt = f"{r['optimal']:.2e}" if r["optimal"] is not None else "not computed"
        lines.append(f"| {ds} | {r['d']} | {r['sigma']:.2f} | " + " | ".join(cells) + f" | {opt} |")

    lines += ["", "## Runtime and entry evaluations (median over trials)", "",
              "| Dataset | Method | Runtime (s) | Entries evaluated | Entries / N^2 |",
              "|---|---|---|---|---|"]
    for ds, r in all_results.items():
        for m in RULES:
            t = np.median(r["methods"][m]["times"])
            ent = int(np.median(r["methods"][m]["entries"]))
            lines.append(f"| {ds} | {m} | {t:.2f} | {ent:,} | {ent / r['N'] ** 2:.4f} |")

    lines += ["", "## Comparison with the paper's Table 1", "",
              "| Dataset | Method | Ours | Paper |", "|---|---|---|---|"]
    for ds, paper in PAPER_TABLE1.items():
        if ds not in all_results:
            continue
        for m, val in paper.items():
            if m == "Optimal":
                ours = all_results[ds]["optimal"]
            else:
                ours = np.median(all_results[ds]["methods"][m]["errors"][:, -1])
            ours_s = f"{ours:.2e}" if ours is not None else "not computed"
            lines.append(f"| {ds} | {m} | {ours_s} | {val:.2e} |")

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-optimal", action="store_true",
                        help="skip the exact eigenvalue computation")
    parser.add_argument("--smoke", action="store_true",
                        help="quick offline test on sklearn's digits data")
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS),
                        help="run only these data sets (default: all)")
    args = parser.parse_args()

    rng = np.random.default_rng(510)
    os.makedirs("results", exist_ok=True)

    if args.smoke:
        names, N, k, n_trials = ["Digits"], 1797, 100, 3
    else:
        names, N, k, n_trials = args.datasets or list(DATASETS), 10_000, 1000, 10

    # Keep earlier results for data sets we are not rerunning
    json_path = "results/real_data_results.json"
    all_results = {}
    if not args.smoke and os.path.exists(json_path):
        with open(json_path) as f:
            for ds, r in json.load(f).items():
                if ds in DATASETS and ds not in names:
                    r["methods"] = {m: {key: np.array(v) for key, v in mr.items()}
                                    for m, mr in r["methods"].items()}
                    all_results[ds] = r
    for name in names:
        print(f"\n=== {name} ===")
        X = load_dataset(name, N, rng)
        print(f"  N = {X.shape[0]}, d = {X.shape[1]}")
        res, sigma = run_dataset(X, k, n_trials, rng)
        opt = None
        if not args.no_optimal:
            print("  computing optimal rank-k error (eigenvalues)...")
            opt = optimal_error(X, sigma, k)
        all_results[name] = {"N": X.shape[0], "d": X.shape[1], "sigma": sigma,
                             "optimal": opt, "methods": res}
        plot_dataset(res, name, f"results/{name.lower()}_errors.png")

    all_results = {ds: all_results[ds] for ds in DATASETS if ds in all_results} or all_results
    write_summary(all_results, k, n_trials, "results/real_data_summary.md")
    if args.smoke:
        raise SystemExit                    # don't overwrite real results with the test

    with open(json_path, "w") as f:
        json.dump({ds: {"N": r["N"], "d": r["d"], "sigma": r["sigma"], "optimal": r["optimal"],
                        "methods": {m: {key: v.tolist() for key, v in mr.items()}
                                    for m, mr in r["methods"].items()}}
                   for ds, r in all_results.items()}, f)