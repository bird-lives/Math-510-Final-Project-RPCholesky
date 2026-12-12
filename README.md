# Randomly Pivoted Cholesky: Reproduction and Comparison

MATH 510 final project (paper recreation).

We implement and compare three ways of choosing columns for a Nyström
approximation of a kernel matrix, following

> Y. Chen, E. N. Epperly, J. A. Tropp, and R. J. Webber, *Randomly pivoted
> Cholesky: Practical approximation of a kernel matrix with few entry
> evaluations*, Comm. Pure Appl. Math. 78 (2025), no. 5, 995–1041.
> https://doi.org/10.1002/cpa.22234

| Method | Pivot rule |
|---|---|
| Uniform | Choose columns uniformly at random, without replacement |
| Greedy | Choose the largest entry of the residual diagonal |
| RPCholesky | Sample a column with probability proportional to the residual diagonal |

All three are run by the same pivoted partial Cholesky routine; only the pivot
rule changes. Every file is commented line by line, explaining both what the
code does and why. Accuracy is measured by the relative trace error
tr(A − Â) / tr(A).

## Setup

Python 3 with numpy, matplotlib and scikit-learn (version 1.2 or newer):

```
pip install numpy matplotlib scikit-learn
```

On Windows, use `py` in place of `python` in every command below
(for example `py -m pip install ...` and `py smile_spiral.py`).

## Files

| File | What it does |
|---|---|
| `RPCholesky.py` | The algorithm (`pivoted_cholesky`), the three pivot rules, and `relative_trace_error`. Running it directly checks the output against the Nyström formula A(:,S) A(S,S)⁺ A(S,:). |
| `smile_spiral.py` | Builds the Smile and Spiral datasets, the Gaussian kernel columns, the error-vs-k experiment, and the plotting function shared by all error plots. |
| `comparisons.py` | Plots the pivots each method chooses on Smile and Spiral. |
| `real_data.py` | Runs the three methods on Letter, MagicTelescope and MNIST. |

## Reproducing the results

Run from this folder. Each command writes its figures and tables to the
locations listed.

| Command | Time | Output |
|---|---|---|
| `python RPCholesky.py` | seconds | Printed correctness check |
| `python smile_spiral.py` | ~1 min | `smile_errors.png`, `spiral_errors.png` |
| `python comparisons.py` | seconds | `smile_pivots.png`, `spiral_pivots.png` |
| `python real_data.py` | ~30 min | `results/real_data_summary.md`, `results/letter_errors.png`, `results/magictelescope_errors.png`, `results/mnist_errors.png`, `results/real_data_results.json` |

Options for `real_data.py`:

- `--datasets Letter MNIST` reruns only the named datasets and keeps the saved
  results for the others.
- `--no-optimal` skips the exact eigenvalue computation (about 2 minutes per
  dataset), which drops the "Optimal" column.
- `--smoke` runs a 3-second offline test on scikit-learn's small digits
  dataset. It only prints a table and saves nothing, so it never touches the
  saved results.

The first full run downloads the three datasets from OpenML and caches them
(by default in `~/scikit_learn_data`).

Random seeds are fixed, so reruns give the same results on the same machine.
Runtimes depend on the hardware.

## Experimental setup

**Smile and Spiral** (N = 10,000 points each)

- Smile: a face circle, a parabolic mouth, and two eyes of 100 points each.
  Gaussian kernel with bandwidth σ = 2.
- Spiral: (e^{0.2t} cos t, e^{0.2t} sin t) with t = s⁶ for s evenly spaced in
  [0, 2]. Gaussian kernel with σ = 1000.
- The point order is shuffled; 100 trials; ranks k = 1 to 150. Error plots
  show the median with a shaded 20%–80% band.

**Real data** (same setup as Table 1 of the paper)

| Dataset | OpenML id | Features d | Points used |
|---|---|---|---|
| Letter | 6 | 16 | Random 10,000 |
| MagicTelescope | 1120 | 10 | Random 10,000 (rows are sorted by class) |
| MNIST | 554 | 784 | First 10,000 of the 60,000 training images, as in the paper |

Every feature is standardized, the Gaussian kernel bandwidth is σ = √d, the
rank is k = 1000, and results are medians over 10 trials. "Optimal" is the
best possible rank-1000 error, from the exact eigenvalues of A.

## Results at a glance

Relative trace error, median of 10 trials at k = 1000:

| Dataset | Uniform | Greedy | RPCholesky | Optimal |
|---|---|---|---|---|
| Letter | 7.30e-3 | 5.90e-3 | **4.86e-3** | 1.66e-3 |
| MagicTelescope | 1.17e-2 | 1.63e-3 | **7.02e-4** | 1.90e-4 |
| MNIST | 1.21e-1 | 1.67e-1 | **1.06e-1** | 5.83e-2 |

- Our MNIST numbers match the paper's Table 1 to three significant figures.
- RPCholesky has the lowest error on every dataset, including Smile and Spiral.
- Uniform misses small regions of the data (the Smile's eyes); greedy wastes
  pivots on outliers (the Spiral's outer arm).
- All three methods evaluate about the same number of kernel entries
  (kN for uniform, (k+1)N for the others) and take about the same time.

Full tables, including runtimes and the 20%–80% ranges, are in
`results/real_data_summary.md`.

## Credits

- The Smile and Spiral generators reproduce `gallery.smile` and
  `gallery.robspiral` from the authors' code:
  https://github.com/eepperly/Randomly-Pivoted-Cholesky
- Real datasets are from OpenML (https://www.openml.org), loaded with
  `sklearn.datasets.fetch_openml`.