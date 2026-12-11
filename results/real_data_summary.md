# Real-data results (rank k = 1000, 10 trials)

## Relative trace error at k = 1000 (median, with 20%-80% range)

| Dataset | d | sigma | Uniform | Greedy | RPCholesky | Optimal |
|---|---|---|---|---|---|---|
| Letter | 16 | 4.00 | 7.30e-03 [7.19e-03, 7.53e-03] | 5.90e-03 [5.90e-03, 5.90e-03] | 4.86e-03 [4.82e-03, 4.88e-03] | 1.66e-03 |
| MagicTelescope | 10 | 3.16 | 1.17e-02 [1.09e-02, 1.27e-02] | 1.63e-03 [1.63e-03, 1.63e-03] | 7.02e-04 [6.94e-04, 7.17e-04] | 1.90e-04 |
| MNIST | 784 | 28.00 | 1.21e-01 [1.21e-01, 1.22e-01] | 1.67e-01 [1.67e-01, 1.67e-01] | 1.06e-01 [1.06e-01, 1.06e-01] | 5.83e-02 |

## Runtime and entry evaluations (median over trials)

| Dataset | Method | Runtime (s) | Entries evaluated | Entries / N^2 |
|---|---|---|---|---|
| Letter | Uniform | 1.96 | 10,000,000 | 0.1000 |
| Letter | Greedy | 1.93 | 10,010,000 | 0.1001 |
| Letter | RPCholesky | 1.94 | 10,010,000 | 0.1001 |
| MagicTelescope | Uniform | 1.07 | 10,000,000 | 0.1000 |
| MagicTelescope | Greedy | 1.04 | 10,010,000 | 0.1001 |
| MagicTelescope | RPCholesky | 1.10 | 10,010,000 | 0.1001 |
| MNIST | Uniform | 41.48 | 10,000,000 | 0.1000 |
| MNIST | Greedy | 43.20 | 10,010,000 | 0.1001 |
| MNIST | RPCholesky | 42.24 | 10,010,000 | 0.1001 |

## Comparison with the paper's Table 1

| Dataset | Method | Ours | Paper |
|---|---|---|---|
| MNIST | Uniform | 1.21e-01 | 1.21e-01 |
| MNIST | Greedy | 1.67e-01 | 1.67e-01 |
| MNIST | RPCholesky | 1.06e-01 | 1.06e-01 |
| MNIST | Optimal | 5.83e-02 | 5.83e-02 |
