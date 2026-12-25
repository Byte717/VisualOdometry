
## E0a (run 20261223-224838-6926, code 28c6de367855324b)

| target | partition | K | merge | max abs err (mean over seeds) | max over seeds | rel err (mean) | shard spread (mean) | max cond(G_j+lam/K I) |
|---|---|---|---|---|---|---|---|---|
| linear | random | 4 | avg | 4.29e-04 | 6.66e-04 | 1.98e-04 | 0.003 | 1.817 |
| linear | random | 4 | size-avg | 4.29e-04 | 6.66e-04 | 1.98e-04 | 0.003 | 1.817 |
| linear | random | 4 | regmean | 4.88e-15 | 6.22e-15 | 1.50e-15 | 0.003 | 1.817 |
| linear | kmeans-x | 4 | avg | 0.001 | 0.001 | 4.68e-04 | 0.003 | 3.681 |
| linear | kmeans-x | 4 | size-avg | 0.001 | 0.001 | 4.63e-04 | 0.003 | 3.681 |
| linear | kmeans-x | 4 | regmean | 5.11e-15 | 7.11e-15 | 1.55e-15 | 0.003 | 3.681 |
| linear | sorted-x1 | 4 | avg | 9.14e-04 | 0.002 | 2.91e-04 | 0.003 | 10.913 |
| linear | sorted-x1 | 4 | size-avg | 9.14e-04 | 0.002 | 2.91e-04 | 0.003 | 10.913 |
| linear | sorted-x1 | 4 | regmean | 5.55e-15 | 7.11e-15 | 1.58e-15 | 0.003 | 10.913 |
| linear | random-400 | 400 | avg | 1.035 | 1.297 | 0.496 | 0.696 | 3.13e+07 |
| linear | random-400 | 400 | size-avg | 1.035 | 1.297 | 0.496 | 0.696 | 3.13e+07 |
| linear | random-400 | 400 | regmean | 5.95e-15 | 8.88e-15 | 1.76e-15 | 0.696 | 3.13e+07 |
| misspec | random | 4 | avg | 0.005 | 0.008 | 0.003 | 0.043 | 1.817 |
| misspec | random | 4 | size-avg | 0.005 | 0.008 | 0.003 | 0.043 | 1.817 |
| misspec | random | 4 | regmean | 4.75e-15 | 6.66e-15 | 1.53e-15 | 0.043 | 1.817 |
| misspec | kmeans-x | 4 | avg | 0.029 | 0.049 | 0.012 | 0.102 | 3.681 |
| misspec | kmeans-x | 4 | size-avg | 0.026 | 0.031 | 0.012 | 0.102 | 3.681 |
| misspec | kmeans-x | 4 | regmean | 5.11e-15 | 7.55e-15 | 1.62e-15 | 0.102 | 3.681 |
| misspec | sorted-x1 | 4 | avg | 0.047 | 0.067 | 0.018 | 0.307 | 10.913 |
| misspec | sorted-x1 | 4 | size-avg | 0.047 | 0.067 | 0.018 | 0.307 | 10.913 |
| misspec | sorted-x1 | 4 | regmean | 5.55e-15 | 7.11e-15 | 1.65e-15 | 0.307 | 10.913 |
| misspec | random-400 | 400 | avg | 1.017 | 1.248 | 0.494 | 0.756 | 3.13e+07 |
| misspec | random-400 | 400 | size-avg | 1.017 | 1.248 | 0.494 | 0.756 | 3.13e+07 |
| misspec | random-400 | 400 | regmean | 5.60e-15 | 9.33e-15 | 1.81e-15 | 0.756 | 3.13e+07 |

RegMean within 1e-9*scale for every row: True (worst max_abs/scale = 3.65e-15); avg >= 1000 x RegMean on sorted-x1 for every seed and target: True; seeds with avg error ordered random < kmeans-x < sorted-x1: {'linear': '1/5', 'misspec': '4/5'}
E0a verdict by the pre-set mark: WORKS

## E0b (run 20261223-224838-6926, code 28c6de367855324b)

full-data optimum: val acc mean 0.652 (seeds [0.6657, 0.6627, 0.6303, 0.6323, 0.668]); Newton iterations [4, 4, 4, 4, 4]; all converged True; |w_full| mean 1.426

| partition | merge | ARI(shards, g) | rel dist | val acc | obj gap/ex | rel dist after 1 Newton | val acc after 1 | obj gap/ex after 1 | rel dist after 2 | mean shard val acc |
|---|---|---|---|---|---|---|---|---|---|---|
| random | avg | -6.23e-05 | 0.027 | 0.652 | 3.15e-05 | 1.17e-04 | 0.652 | 8.39e-10 | 3.83e-09 | 0.647 |
| random | hess | -6.23e-05 | 0.011 | 0.652 | 7.52e-06 | 4.14e-05 | 0.652 | 1.03e-10 | 5.46e-10 | 0.647 |
| - | zero | n/a | 1.000 | 0.494 | 0.069 | 0.130 | 0.652 | 0.001 | 0.006 | n/a |
| kmeans-x | avg | 1.000 | 4.498 | 0.545 | 2.033 | 186.680 | 0.444 | 121.111 | 1.37e+06 | 0.614 |
| kmeans-x | hess | 1.000 | 0.612 | 0.644 | 0.023 | 0.079 | 0.652 | 3.79e-04 | 0.002 | 0.614 |
| sorted-x1 | avg | 0.426 | 0.607 | 0.597 | 0.160 | 0.885 | 0.575 | 0.310 | 7.622 | 0.614 |
| sorted-x1 | hess | 0.426 | 0.293 | 0.649 | 0.005 | 0.017 | 0.652 | 2.47e-05 | 1.33e-04 | 0.614 |

shard Newton runs that did not converge: 0

Paired val-acc differences vs the full-data optimum (points; mean [95% CI] over seeds):
- random / avg: merge +0.01 [-0.05, +0.06]; after 1 Newton +0.00 [+0.00, +0.00]
- random / hess: merge +0.03 [-0.01, +0.07]; after 1 Newton +0.00 [+0.00, +0.00]
- kmeans-x / avg: merge -10.65 [-12.82, -8.77]; after 1 Newton -20.80 [-22.77, -18.83]
- kmeans-x / hess: merge -0.77 [-1.18, -0.38]; after 1 Newton +0.02 [-0.07, +0.11]
- sorted-x1 / avg: merge -5.47 [-8.67, -2.26]; after 1 Newton -7.70 [-15.16, -1.87]
- sorted-x1 / hess: merge -0.30 [-0.48, -0.09]; after 1 Newton +0.01 [-0.05, +0.05]

## E0c (run 20261223-224838-6926, code 28c6de367855324b)

base: steps to 80% val [125, 100, 150, 150, 125], val acc [0.8073, 0.802, 0.8043, 0.8077, 0.8123], params 1761
ARI with g (diagnostic): kmeans-h: 0.524, 0.496, 0.894, 0.417, 0.678; random: -0.000, 0.000, -0.000, -0.000, 0.000; kmeans-x: 1.000, 1.000, 1.000, 1.000, 1.000
shard sizes kmeans-h: [[1331, 2648, 1403, 618], [1030, 3020, 1072, 878], [1681, 1535, 1495, 1289], [1575, 1072, 1065, 2288], [2239, 1404, 1578, 779]]


### torch.float64: median relative error |meas - pred| / |pred| over ordered pairs x seeds

| partition | pairs | eta=0.1 | eta=0.01 | eta=0.001 | eta=0.0001 | slope 1e-1..1e-3 |
|---|---|---|---|---|---|---|
| kmeans-h | all 16 | 0.305 | 0.039 | 0.003 | 3.85e-04 | 1.00 |
| kmeans-h | j=k | 1.098 | 0.127 | 0.012 | 9.70e-04 | 0.98 |
| kmeans-h | j!=k | 0.212 | 0.020 | 0.002 | 2.20e-04 | 1.00 |
| random | all 16 | 0.417 | 0.041 | 0.004 | 4.19e-04 | 1.00 |
| random | j=k | 0.415 | 0.041 | 0.004 | 4.21e-04 | 1.00 |
| random | j!=k | 0.417 | 0.041 | 0.004 | 4.18e-04 | 1.00 |
| kmeans-x | all 16 | 0.246 | 0.028 | 0.002 | 2.26e-04 | 1.03 |
| kmeans-x | j=k | 1.314 | 0.126 | 0.012 | 0.001 | 1.01 |
| kmeans-x | j!=k | 0.170 | 0.016 | 0.001 | 1.57e-04 | 1.06 |

median normalised error |meas - pred| / (eta |g_j| |g_k|), all ordered pairs:

| partition | eta=0.1 | eta=0.01 | eta=0.001 | eta=0.0001 |
|---|---|---|---|---|
| kmeans-h | 0.089 | 0.010 | 9.93e-04 | 1.09e-04 |
| random | 0.407 | 0.039 | 0.004 | 4.06e-04 |
| kmeans-x | 0.016 | 0.002 | 1.42e-04 | 1.64e-05 |

additivity of the summed step theta0 - eta * sum_j gbar_j: median |meas_sum - pred_sum| / |pred_sum| over shards k x seeds:

| partition | eta=0.1 | eta=0.01 | eta=0.001 | eta=0.0001 |
|---|---|---|---|---|
| kmeans-h | 1.720 | 0.234 | 0.021 | 0.002 |
| random | 1.528 | 0.162 | 0.016 | 0.002 |
| kmeans-x | 1.319 | 0.116 | 0.012 | 0.001 |

### torch.float32: median relative error |meas - pred| / |pred| over ordered pairs x seeds

| partition | pairs | eta=0.1 | eta=0.01 | eta=0.001 | eta=0.0001 | slope 1e-1..1e-3 |
|---|---|---|---|---|---|---|
| kmeans-h | all 16 | 0.305 | 0.043 | 0.005 | 0.002 | 0.91 |
| kmeans-h | j=k | 1.098 | 0.127 | 0.012 | 0.002 | 0.98 |
| kmeans-h | j!=k | 0.212 | 0.022 | 0.003 | 0.003 | 0.94 |
| random | all 16 | 0.417 | 0.041 | 0.004 | 4.82e-04 | 1.00 |
| random | j=k | 0.415 | 0.041 | 0.004 | 4.75e-04 | 1.00 |
| random | j!=k | 0.417 | 0.041 | 0.004 | 4.82e-04 | 1.00 |
| kmeans-x | all 16 | 0.246 | 0.028 | 0.005 | 0.004 | 0.85 |
| kmeans-x | j=k | 1.314 | 0.126 | 0.012 | 0.002 | 1.01 |
| kmeans-x | j!=k | 0.170 | 0.015 | 0.002 | 0.009 | 0.93 |

median normalised error |meas - pred| / (eta |g_j| |g_k|), all ordered pairs:

| partition | eta=0.1 | eta=0.01 | eta=0.001 | eta=0.0001 |
|---|---|---|---|---|
| kmeans-h | 0.089 | 0.010 | 0.001 | 5.60e-04 |
| random | 0.407 | 0.039 | 0.004 | 4.63e-04 |
| kmeans-x | 0.016 | 0.002 | 1.59e-04 | 5.19e-04 |

additivity of the summed step theta0 - eta * sum_j gbar_j: median |meas_sum - pred_sum| / |pred_sum| over shards k x seeds:

| partition | eta=0.1 | eta=0.01 | eta=0.001 | eta=0.0001 |
|---|---|---|---|---|
| kmeans-h | 1.720 | 0.234 | 0.021 | 0.002 |
| random | 1.528 | 0.162 | 0.016 | 0.002 |
| kmeans-x | 1.319 | 0.116 | 0.011 | 0.002 |

### cross-shard alignment (float64)

c_lit = sum_{j!=k} gbar_j.gbar_k / sum_j |gbar_j|^2 (SPEC formula, IID limit K-1 = 3); c_norm = c_lit / (K-1) (IID limit 1, orthogonal 0)

| partition | c_lit per seed | c_norm mean [95% CI] | c_norm per seed |
|---|---|---|---|
| random | 2.800, 2.791, 2.829, 2.913, 2.850 | 0.946 [0.934, 0.959] | 0.933, 0.930, 0.943, 0.971, 0.950 |
| kmeans-h | 0.122, 0.390, -0.015, 0.423, 0.083 | 0.067 [0.017, 0.117] | 0.041, 0.130, -0.005, 0.141, 0.028 |
| kmeans-x | -0.010, 0.127, -0.101, -0.017, 0.009 | 0.001 [-0.021, 0.024] | -0.003, 0.042, -0.034, -0.006, 0.003 |
| oracle-g(diag) | -0.010, 0.127, -0.101, -0.017, 0.009 | 0.001 [-0.021, 0.024] | -0.003, 0.042, -0.034, -0.006, 0.003 |

paired c_norm(kmeans-h) - c_norm(random): -0.879 [-0.927, -0.831]

E0c mark (float64, kmeans-h, all pairs): slope 1.001, median rel err at eta=1e-3 0.003 -> WORKS
