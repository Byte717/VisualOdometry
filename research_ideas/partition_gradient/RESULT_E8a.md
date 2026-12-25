# RESULT E8a: the seed's share of the trained weights under weight decay (SGD) and under AdamW

2026-12-24. SPEC: `SPEC_E8.md`, section E8a (pre-registered before any E8 run). CPU only, 1 thread, `nice -n 15`,
Python `~/.venvs/orin/bin/python` (torch 2.14.1). No downloads, no internet. Every number below is printed by
`code/e8a_analyze.py` (output: `logs/e8a_analyze.log`) from `results/e8a_*.jsonl`. Check 2 also reads
`results/e7a_runs_*.jsonl`, and one extra check reads `results/e7b_posthoc_final.jsonl`. Test accuracy, final
seeds 0-9, unless stated.

**Revised after review round 1** (`verify/E8a_r1/REVIEW.md`) **and round 2** (`verify/E8a_r2/REVIEW.md`, wording
only; last section). The section "Repair after review round 1" at the
end lists every round-1 change. No verdict changed. The numbers added in the repair come from `code/e8a_r1_analyze.py`
(output: `logs/e8a_r1_analyze.log`), which reads the same records plus two new exploratory record files.

**Short answer.**
- **HE1 (primary) is supported on all three tasks.** `seedA` stores a_T W_0 plus a K-FAC truncation of
  W - a_T W_0, where a_T comes from the recipe. At the primary setting (SGD, rho 0.1) it is never HURTS against
  compressing W (`kfac-W`) in any of the 27 cells. On digits10 it WORKS in every cell with a_T >= 0.3 (+23.5 to
  +6.3 points), and also at a_T 0.1 and 0.03 (+1.2, +1.1). Where a_T < 1e-3 it gives the same test accuracy as `kfac-W` at rho 0.1 (60/60 nets). So the
  a_T scaling removes E7a's large penalty under decay: at decay 3e-2 on digits10, `seed` scores 0.527, while
  `seedA` and `kfac-W` both score 0.952. It does not add anything over `kfac-W` once a_T is small. Outside the
  primary setting some cells are HURTS: global at rho 0.05; global under AdamW at the SPEC's lr grid; one planted
  AdamW cell at rho 0.2 (-0.51); digits10 in the int8 protocol at a_T < 1e-3 (section 4 and the repair section).
- **HE2 is not supported (2 of 3 tasks fail).** Subtracting a_T W_0 beats subtracting the full W_0 on planted in
  every cell with a_T <= 0.7. On digits10 the opposite holds at a_T 0.7 and 0.5: `seed` beats `seedA` by 4.4 and
  4.6 points (HURTS). On global three cells are not WORKS.
- **HE3 is not supported.** In the K-FAC metric, the trained W holds much more of W_0 than a_T says. The median
  |c_l - a_T| is 0.31 to 1.27 in every SGD cell except one degenerate cell (global, decay 3e-2, where every net
  collapsed to W ~ 0). The median c_l at decay 0 is 1.31 (digits10), 1.41 (planted) and 2.24 (global). This
  excess is specific to the K-FAC metric. In the plain (Frobenius) metric the projection of W on W_0 stays close
  to a_T: the median of (projection - a_T) is +0.025 (exploratory, repair section).
- **HE4: as predicted on digits10, not as predicted on planted and global.** On digits10 the val-picked choice is
  decay 3e-2 with plain `kfac-W` (no seed). It beats E7's default (decay 0, `seed`) by +5.7 [+4.1, +7.3] (WORKS).
  On planted the pick is the default itself (difference exactly 0, FAILS). On global the pick gains
  +0.1 (FAILS). UNCLEAR had been predicted for both.
- **HE5: digits10 UNCLEAR (predicted WORKS).** Under Adam (lambda 0, the SPEC's lr grid) keeping the seed pays
  about as much as under SGD: Adv +20.7 vs +23.5, difference +2.8 [-0.6, +6.2]. The Adam lr picks sit at the grid
  edge. One lr step past it (exploratory, repair section) Adam is stronger, and the digits10 difference becomes
  -5.0 [-11.8, +1.0] (still UNCLEAR, sign flipped). Global's HE5 WORKS becomes FAILS there.
- **Check 1 (pure decay) failed as worded in float32**: SGD passes 21/24 runs, AdamW with the SPEC formula 0/27.
  It holds exactly in float64. The cause is float32 rounding, shown exactly. AdamW: torch rounds the per-step
  factor (1 - eta lambda) to float32. SGD: rounding and underflow at a_T <= 6e-18. I continued and say why in
  sections 2 and 7. Checks 2 and 3 pass exactly.

## Symbols
- Layer l has weight W_l (m x n, outputs x inputs). W_0,l is its seeded random start (`common.MLP(..., seed=s)`).
  W_T is the trained weight (written W). Delta W = W - W_0.
- eta = learning rate, mu = 0.9 = SGD momentum, lambda = weight decay, T = number of steps.
- **a_T** = the coefficient of W_0 in W_T. For SGD (coupled L2 on all parameters, E7a's optimiser) it comes from
  the exact recurrence b_t = mu b_{t-1} + lambda a_t (b_{-1} = 0), a_{t+1} = a_t - eta b_t, a_0 = 1. For AdamW the
  SPEC formula is (1 - eta lambda)^T. The arms use fl32(1 - eta lambda)^T, the factor that float32 torch actually
  applies (deviation 1). Both values are recorded (`a_T`, `a_T_spec`); they differ by at most 1.1e-4 relative.
- **R** = W - a_T W_0, the part of W the data produced (a weighted sum of data gradients).
- S_h, S_g = K-FAC moments over the last 30% of steps. A = S_h^1/2, B = S_g^1/2, damped by 0.01 x mean diagonal
  (`e6c_kfac.sqrt_pair`). [M]_r = best rank-r approximation.
- **c_l** = <B W_l A, B W_0,l A> / |B W_0,l A|^2 = the projection of W_l on W_0,l in the K-FAC metric, stored as
  fp32. Repair only: the plain-metric projection is <W_l, W_0,l> / |W_0,l|^2; a placebo projection uses W_0,l' =
  the seeded init of seed + 1000 in place of W_0,l.
- Arms (post-hoc; greedy allocation, E6d's rule; fp32 factors; biases stored in full and not counted):
  - `kfac-W` = B^-1 [B W A]_r A^-1;
  - `seed` = W_0 + B^-1 [B Delta W A]_r A^-1 (E7a's `seed+kfac-dW`);
  - `seedA` = a_T W_0 + B^-1 [B R A]_r A^-1;
  - `seedC` = c_l W_0 + B^-1 [B (W - c_l W_0) A]_r A^-1.
- **rho** = rank fraction that sets the budget. Budget = sum_l max(1, round(rho min(m_l, n_l))) (m_l + n_l) stored
  values, as in E7a. Primary rho = 0.1.
- Bytes protocol (secondary): int8 factors at beta = 0.05, E7b's accounting. Budget = floor(0.05 x 4 x dense
  weight values) bytes. One component costs m + n + 8 bytes. The seed costs 8 bytes in `seed`, `seedA` and
  `seedC`. `seedC` also pays 4 bytes per layer for c_l.
- Adv = acc(`seed`) - acc(`kfac-W`). Adv_A = acc(`seedA`) - acc(`kfac-W`). Both at rho 0.1, in accuracy points.
- Differences are paired per seed: mean [95% percentile bootstrap CI] wins/n (`common.paired_ci`). Marks:
  - **HURTS**: mean <= -0.5 and CI upper < 0;
  - **WORKS**: mean >= +0.5 and CI lower > 0;
  - **FAILS**: CI upper < +0.5;
  - **UNCLEAR**: otherwise.

  A HURTS cell also meets the FAILS rule; it is shown as HURTS.
- **Cell** = (task, decay). Decay ids: `wd0`, `wd0.001`, `wd0.01`, `wd0.03` are E7a's decays. `aT0.9` etc. are the
  decays bisected to that a_T target. "Cells with a_T >= 0.3" use the nominal a_T: the target where there is one,
  else the exact a_T (deviation 7). For the primary SGD cells both rules select the same cells.
- erank90 = number of singular values holding 90% of |M|_F^2. "Relative" means divided by min(m, n). Hidden
  layers = layers 0-4; layer 5 is the output layer.
- Q = sum_l |Delta W_l|^2 / sum_l |W_0,l|^2 (E7a's "R", labelled `R` in the log; renamed here to avoid a clash
  with the matrix R).
- Collapsed = dense test < chance + 0.10 (digits10 < 0.2; planted and global < 0.6), as in E7a.

## 1. Commands, code identities, exit statuses

All commands run from `code/` as
`OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -W ignore::UserWarning <script> <args>`. The warning
filter only hides PyTorch's full-backward-hook notice; the hooks are E6c's. At most 2 of my processes ran at a
time.

| command | what it does | records | log | exit |
|---|---|---|---|---|
| `e8a_run.py selftest` | SPEC worked examples of a_T; my generic trainer with E7a's SGD equals `train_record_wd` bit for bit (one net per task) | `results/e8a_selftest.jsonl` (7 rows) | `logs/e8a_selftest.log` | 0, `SELFTEST PASS` |
| `e8a_run.py check1` | built-in check 1, 102 pure-decay runs | `results/e8a_check1.jsonl` (102) | `logs/e8a_check1.log` | 0 |
| `e8a_run.py grid` | decay grids (bisection) | `results/e8a_grid.jsonl` (63) | `logs/e8a_grid.log` | 0 |
| `e8a_run.py sgd a digits10,planted all all` | SGD, 9 decays x 13 seeds x 2 tasks = 234 nets | `results/e8a_sgd_a.jsonl` (3978) | `logs/e8a_sgd_a.log` | 0, errors 0 |
| `e8a_run.py adamtune digits10,planted,global` | AdamW lr grid at lambda 0, tuning seeds (val only), 27 nets | `results/e8a_adamtune.jsonl` (459) | `logs/e8a_adamtune.log` | 0, errors 0 |
| `e8a_run.py adam a digits10,planted,global all all` | AdamW at the picked lr, 4 decays x 13 seeds x 3 tasks = 156 nets | `results/e8a_adam_a.jsonl` (2652) | `logs/e8a_adam_a.log` | 0, errors 0 |
| `e8a_run.py sgd b global all all` | SGD global, 117 nets | `results/e8a_sgd_b.jsonl` (1989) | `logs/e8a_sgd_b.log` | 0, errors 0 |
| `e8a_analyze.py --fig` | every table here, the figure and its CSV | `figures/e8a_adv_vs_aT.png`, `.csv` | `logs/e8a_analyze.log` | 0 |

- Code identity of every record: **b4b6731d1ee23902** (`common.code_identity` of `e8a_run.py`, `common.py`,
  `e6c_kfac.py`, `e6d_alloc.py`, `e7a_sweep.py`, `e7b_lib.py`). I recomputed it after the runs; it is unchanged.
- Analysis script identity: b6fa401744fab1ee (final version; see deviation 9 for its edits after the runs).
- 534 nets in the run files, 8544 compression rows, 0 code errors. No row was moved or deleted. No file was
  superseded.
- Imported, not copied: `train_record_wd`, `_measure`, `tr`, `eval_with`, `energy_rank` (`e7a_sweep.py`);
  `greedy` (`e6d_alloc.py`); `sqrt_pair` and `picked_recipes` (`e6c_kfac.py`); the byte, quantisation, whitened-SVD,
  balanced-factor and greedy functions of `e7b_lib.py`. The `kfac-W` and `seed` rows come from E7a's own
  `_measure` for every net. `seedA` and `seedC` use the same helpers. The AdamW trainer (`train_record_opt` with
  `torch.optim.AdamW(params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=lambda)`) is E7a's training function
  with the optimiser passed in. Same init, minibatch stream, recording window and hooks. With E7a's SGD it
  reproduces `train_record_wd` bit for bit (selftest, 3/3 tasks).
- Tuning-seed rows (100-102) carry val only. Their test fields were removed before writing (`test_removed: true`).

## 2. Built-in checks

### Check 1: pure decay (must pass before any table)
Every parameter's `.grad` was set to zero before each optimiser step, for the recipe's steps (seed 0). Then each
layer's W_T was compared with a_T W_0. The table gives the maximum relative error |W_T - a_T W_0|_F / |a_T W_0|_F
over layers. I ran a superset of the SPEC's "two decays each": every non-zero SGD decay of the grid (8 per task),
and every AdamW lr of the grid x the 3 non-zero targets (9 per task), in float32 (as trained) and in float64.

| optimiser, precision | a_T used | runs | max error | runs < 1e-5 |
|---|---|---|---|---|
| SGD, float64 | recurrence | 24 | 9.30e-15 | 24/24 |
| SGD, float32 | recurrence | 24 | 98.4 | 21/24 |
| SGD, float32, E7a's decays 1e-3 and 1e-2 only | recurrence | 6 | 6.49e-06 | 6/6 |
| AdamW, float64 | SPEC (1 - eta lambda)^T | 27 | 3.57e-15 | 27/27 |
| AdamW, float32 | SPEC (1 - eta lambda)^T | 27 | 1.13e-04 | 0/27 |
| AdamW, float32 | fl32(1 - eta lambda)^T | 27 | 1.97e-06 | 27/27 |

The biases start at 0 and stay exactly 0 (max |b| = 0.0).

The three SGD float32 runs that miss are all at decay 3e-2:
- digits10 and planted: 1.33e-5, where a_T = 6.0e-18.
- global: 98.4, where a_T = 4.5e-46. That is below the smallest positive float32 number (1.4e-45), so the float32
  weights cannot hold a_T W_0.

In float32, torch multiplies each AdamW parameter by the scalar 1 - eta lambda after rounding the scalar to
float32. Over T steps the rounding error delta of that factor compounds to about T delta (up to 1.1e-4 here).

**Outcome.** In exact arithmetic (float64) the recurrence and the optimiser calls agree to 1e-14 for both optimisers
at every decay. So neither "the recurrence is wrong" nor "the optimiser call is wrong" holds, and those are the
SPEC's two named reasons to stop. I therefore did not stop E8a. In float32 the check as worded fails for AdamW
with the SPEC formula and for SGD at decay 3e-2. AdamW passes with the float32-rounded factor, which E8a uses.
At decay 3e-2, a_T W_0 is far below float32 resolution of W, so the size of the error there cannot change an arm.
These are deviations 1-2.

### Check 2: E7a reproduction (exact float equality, final seeds, decays 0, 1e-3, 1e-2, 3e-2)

| item | equal |
|---|---|
| dense test accuracy (required) | 120/120 |
| `kfac-W` greedy rho 0.1 test (required) | 120/120 |
| `seed` greedy rho 0.1 test (required) | 120/120 |
| dense val; both arms at rho 0.05 and 0.2 (test); ranks and val at all three rho | 120/120 in each of 11 further items |

**Check 2 passed.**

### Check 3: at decay 0 (a_T = 1), `seedA` equals `seed`
Ranks, val and (final seeds) test are equal in 312/312 rows: SGD decay 0 and AdamW lambda 0, all 13 seeds, rho 0.05 /
0.1 / 0.2 and the int8 protocol. **Passed.**

Extra check, not in the SPEC: the int8 `seed` arm at SGD decay 0 and beta 0.05 equals E7b's `seed+kfac-dW-q8`
rows (test, ranks, bytes) in 30/30 nets.

### Decay grids (a_T exact at the rounded lambda)
- digits10 and planted (eta 0.03, T 4000):

  | decay id | lambda | a_T |
  |---|---|---|
  | aT0.9 | 8.8e-5 | 0.900 |
  | aT0.7 | 2.98e-4 | 0.700 |
  | aT0.5 | 5.78e-4 | 0.500 |
  | wd0.001 | 1e-3 | 0.301 |
  | aT0.1 | 1.91e-3 | 0.100 |
  | aT0.03 | 2.9e-3 | 0.0302 |
  | wd0.01 | 1e-2 | 4.4e-6 |
  | wd0.03 | 3e-2 | 6.04e-18 |

- global (eta 0.1, T 2000):

  | decay id | lambda | a_T |
  |---|---|---|
  | aT0.9 | 5.29e-5 | 0.900 |
  | aT0.7 | 1.79e-4 | 0.700 |
  | aT0.5 | 3.47e-4 | 0.500 |
  | wd0.001 | 1e-3 | 0.134 |
  | aT0.1 | 1.14e-3 | 0.101 |
  | aT0.03 | 1.73e-3 | 0.0301 |
  | wd0.01 | 1e-2 | 2.16e-10 |
  | wd0.03 | 3e-2 | 4.46e-46 |

  The SPEC's worked examples are reproduced: 0.301, 4.4e-6, 6.0e-18 and 0.134.
- AdamW lr picked on dense val (tuning seeds, lambda 0) from {3e-4, 1e-3, 3e-3}:

  | task | mean val at 3e-4 / 1e-3 / 3e-3 | picked lr |
  |---|---|---|
  | digits10 | 0.9526 / 0.9545 / 0.9601 | 3e-3 |
  | planted | 0.8788 / 0.8749 / 0.8750 | 3e-4 |
  | global | 0.8251 / 0.8327 / 0.8644 | 3e-3 |

  All three picks sit at an edge of the grid (section 8).
- AdamW lambda for a_T = 0.7 / 0.3 / 0.03:

  | task | lambda | a_T |
  |---|---|---|
  | digits10 | 0.0297 / 0.1 / 0.292 | 0.700 / 0.301 / 0.0300 |
  | planted | 0.297 / 1 / 2.92 | 0.700 / 0.301 / 0.0300 |
  | global | 0.0594 / 0.201 / 0.584 | 0.700 / 0.299 / 0.0300 |

## 3. Pre-registered hypotheses (rho = 0.1 greedy, final seeds, SGD unless stated)

### HE1 (primary): Adv_A = acc(`seedA`) - acc(`kfac-W`)
Prediction: (a) Adv_A is not HURTS in any cell; (b) on digits10, Adv_A WORKS in every cell with a_T >= 0.3.

| task | decay | a_T | dense | `seedA` | `kfac-W` | Adv_A mean [CI] wins/n | mark |
|---|---|---|---|---|---|---|---|
| digits10 | wd0 | 1 | 0.963 | 0.895 | 0.660 | +23.5 [+19.7, +26.4] 10/10 | WORKS |
| digits10 | aT0.9 | 0.9 | 0.969 | 0.900 | 0.710 | +18.9 [+15.3, +22.4] 10/10 | WORKS |
| digits10 | aT0.7 | 0.7 | 0.972 | 0.894 | 0.763 | +13.1 [+11.0, +15.2] 10/10 | WORKS |
| digits10 | aT0.5 | 0.5 | 0.976 | 0.881 | 0.787 | +9.3 [+6.9, +11.7] 10/10 | WORKS |
| digits10 | wd0.001 | 0.301 | 0.979 | 0.893 | 0.831 | +6.3 [+3.6, +9.4] 10/10 | WORKS |
| digits10 | aT0.1 | 0.1 | 0.979 | 0.905 | 0.892 | +1.2 [+0.6, +1.9] 8/10 | WORKS |
| digits10 | aT0.03 | 0.0302 | 0.977 | 0.926 | 0.915 | +1.1 [+0.1, +2.3] 8/10 | WORKS |
| digits10 | wd0.01 | 4.4e-06 | 0.976 | 0.945 | 0.945 | +0.0 [+0.0, +0.0] 0/10 | FAILS |
| digits10 | wd0.03 | 6.04e-18 | 0.966 | 0.952 | 0.952 | +0.0 [+0.0, +0.0] 0/10 | FAILS |
| planted | wd0 | 1 | 0.882 | 0.885 | 0.878 | +0.7 [+0.2, +1.1] 8/10 | WORKS |
| planted | aT0.9 | 0.9 | 0.885 | 0.887 | 0.884 | +0.4 [-0.0, +0.7] 7/10 | UNCLEAR |
| planted | aT0.7 | 0.7 | 0.882 | 0.887 | 0.883 | +0.4 [+0.0, +0.8] 6/10 | UNCLEAR |
| planted | aT0.5 | 0.5 | 0.886 | 0.889 | 0.888 | +0.1 [-0.1, +0.4] 7/10 | FAILS |
| planted | wd0.001 | 0.301 | 0.884 | 0.886 | 0.887 | -0.1 [-0.3, -0.0] 3/10 | FAILS |
| planted | aT0.1 | 0.1 | 0.882 | 0.882 | 0.882 | +0.0 [-0.0, +0.1] 8/10 | FAILS |
| planted | aT0.03 | 0.0302 | 0.880 | 0.880 | 0.880 | -0.0 [-0.0, +0.0] 3/10 | FAILS |
| planted | wd0.01 | 4.4e-06 | 0.843 | 0.843 | 0.843 | +0.0 [+0.0, +0.0] 0/10 | FAILS |
| planted | wd0.03 | 6.04e-18 | 0.668 | 0.668 | 0.668 | +0.0 [+0.0, +0.0] 0/10 | FAILS |
| global | wd0 | 1 | 0.887 | 0.894 | 0.896 | -0.2 [-0.4, +0.0] 2/10 | FAILS |
| global | aT0.9 | 0.9 | 0.889 | 0.894 | 0.898 | -0.4 [-0.5, -0.4] 0/10 | FAILS |
| global | aT0.7 | 0.7 | 0.888 | 0.892 | 0.894 | -0.2 [-0.3, -0.1] 2/10 | FAILS |
| global | aT0.5 | 0.5 | 0.890 | 0.894 | 0.895 | -0.1 [-0.3, -0.0] 4/10 | FAILS |
| global | wd0.001 | 0.134 | 0.881 | 0.883 | 0.883 | -0.0 [-0.1, +0.0] 3/10 | FAILS |
| global | aT0.1 | 0.101 | 0.883 | 0.884 | 0.884 | -0.0 [-0.0, +0.0] 4/10 | FAILS |
| global | aT0.03 | 0.0301 | 0.880 | 0.881 | 0.881 | -0.0 [-0.0, +0.0] 2/10 | FAILS |
| global | wd0.01 | 2.16e-10 | 0.756 | 0.756 | 0.756 | +0.0 [+0.0, +0.0] 0/10 | FAILS |
| global | wd0.03 | 4.46e-46 | 0.499 | 0.499 | 0.499 | +0.0 [+0.0, +0.0] 0/10 | FAILS |

**HE1: supported on digits10, planted and global.**
- (a) holds in all 27 cells: no cell is HURTS.
- (b) holds on digits10: all five cells with a_T >= 0.3 WORK.

Four cells have a negative mean with CI upper below 0, but the mean is above the HURTS threshold of -0.5:
- planted wd0.001: -0.143;
- global aT0.9: -0.437;
- global aT0.7: -0.214;
- global aT0.5: -0.139.

On global, `seedA` is slightly below `kfac-W` while a_T >= 0.5. Two of the "+0.0, 0/10" cells are degenerate: in
global wd0.03 every net collapsed to chance (0.499), and planted wd0.03 has 4 collapsed nets.

What the cells with a_T < 1e-3 show (diagnostic added after the runs): there `seedA` and `kfac-W` give identical
test accuracy in 60/60 nets, with identical ranks in 56/60. So `seedA` falls back to compressing W where the
recipe has erased W_0, as the theory says. That removes E7a's penalty (digits10 wd0.03: `seed` 0.527, `seedA`
0.952). The advantage of keeping the seed shrinks with a_T: on digits10 it falls from +23.5 at a_T = 1 to +1.1 at
a_T = 0.03.

### HE2: `seedA` - `seed`. Prediction: WORKS in every cell with a_T <= 0.7, on every task

| decay | a_T (digits10, planted / global) | digits10 | planted | global |
|---|---|---|---|---|
| wd0 | 1 / 1 | +0.0 [+0.0, +0.0] FAILS (identical, check 3) | +0.0 FAILS | +0.0 FAILS |
| aT0.9 | 0.9 / 0.9 | -1.6 [-2.4, -0.6] 1/10 HURTS | +0.2 [+0.2, +0.4] 9/10 FAILS | +0.1 [+0.1, +0.2] 10/10 FAILS |
| aT0.7 | 0.7 / 0.7 | **-4.4 [-6.2, -2.8] 0/10 HURTS** | +0.7 [+0.5, +1.0] 10/10 WORKS | **+0.3 [+0.0, +0.4] 9/10 FAILS** |
| aT0.5 | 0.5 / 0.5 | **-4.6 [-7.1, -2.1] 2/10 HURTS** | +2.0 [+1.3, +2.7] 10/10 WORKS | **+0.4 [+0.1, +0.6] 8/10 UNCLEAR** |
| wd0.001 | 0.301 / 0.134 | **+0.2 [-2.5, +2.8] 6/10 UNCLEAR** | +3.5 [+2.4, +4.6] 10/10 WORKS | +2.7 [+0.6, +5.7] 9/10 WORKS |
| aT0.1 | 0.1 / 0.101 | +11.8 [+7.9, +16.2] 10/10 WORKS | +4.6 [+1.8, +8.5] 9/10 WORKS | +1.8 [+0.6, +3.2] 9/10 WORKS |
| aT0.03 | 0.0302 / 0.0301 | +18.5 [+14.6, +22.3] 10/10 WORKS | +3.9 [+2.7, +5.2] 10/10 WORKS | +1.7 [+1.0, +2.4] 10/10 WORKS |
| wd0.01 | 4.4e-6 / 2.2e-10 | +31.2 [+29.2, +33.3] 10/10 WORKS | +7.1 [+2.5, +12.2] 8/10 WORKS | +3.8 [+0.7, +8.3] 6/10 WORKS |
| wd0.03 | 6.0e-18 / 4.5e-46 | +42.5 [+38.2, +47.1] 10/10 WORKS | +2.3 [+0.1, +4.8] 4/10 WORKS | **+0.0 [+0.0, +0.0] 0/10 FAILS** (all collapsed) |

Cells shown in bold are the cells with a_T <= 0.7 that break the prediction.

Mean accuracies (`seedA` / `seed`):
- digits10 at aT0.7: 0.894 / 0.938;
- digits10 at aT0.5: 0.881 / 0.926.

**HE2: not supported.**
- planted: supported (all 7 cells with a_T <= 0.7 WORK).
- digits10: not supported (aT0.7 HURTS, aT0.5 HURTS, wd0.001 UNCLEAR).
- global: not supported (aT0.7 FAILS, aT0.5 UNCLEAR, wd0.03 FAILS; the last is degenerate).

Planted's "supported" rests partly on planted wd0.03, where 4 of 10 nets collapsed. One collapsed net (seed 7)
contributes +9.8. With the collapsed nets left out, that cell is +2.2 [-0.5, +5.0] 3/6, UNCLEAR, and planted
would also be not supported. The SPEC and E7a keep collapsed nets, so the verdict stands as written. Global wd0.01
stays WORKS without its 2 collapsed nets: +4.7 [+1.1, +10.1] 6/8 (repair section, R3).

On digits10 at moderate decay, removing the full W_0 leaves a residual that compresses better than R = W - a_T W_0.
HE3 below fits this: there W still holds about 1.0 x W_0 in the K-FAC metric (median c_l 1.07 at aT0.7, 0.98 at
aT0.5). In the plain metric it holds about a_T x W_0 (0.73 and 0.55; repair section, R7). It is a description, not
a tested explanation.

### HE3: c_l against a_T. Prediction: the median over nets and hidden layers of |c_l - a_T| <= 0.1 at every decay
Final seeds (10 nets x 5 hidden layers = 50 values per cell).

| decay | digits10: median c_l / median abs(c_l - a_T) | planted | global |
|---|---|---|---|
| wd0 (a_T 1) | 1.312 / 0.312 | 1.408 / 0.408 | 2.241 / 1.241 |
| aT0.9 | 1.214 / 0.315 | 1.393 / 0.493 | 2.122 / 1.222 |
| aT0.7 | 1.072 / 0.372 | 1.241 / 0.542 | 1.911 / 1.211 |
| aT0.5 | 0.985 / 0.485 | 1.211 / 0.711 | 1.767 / 1.267 |
| wd0.001 (0.301; global 0.134) | 0.935 / 0.634 | 1.114 / 0.813 | 1.339 / 1.205 |
| aT0.1 | 0.926 / 0.826 | 1.035 / 0.935 | 1.281 / 1.181 |
| aT0.03 | 0.937 / 0.907 | 1.002 / 0.972 | 1.136 / 1.106 |
| wd0.01 | 0.952 / 0.952 | 0.980 / 0.980 | 0.813 / 0.813 |
| wd0.03 | 1.017 / 1.017 | 0.851 / 0.851 | -0.000 / 0.000 (degenerate: W ~ 0) |

**HE3: not supported.** The median exceeds 0.1 in 26 of 27 cells. The exception is global wd0.03, where all nets
collapsed, W ~ 0, and c_l = 0 = a_T trivially. Pooled over the three tasks per decay id, the median is 0.41 to 0.94
(all above 0.1).

c_l stays near or above 1 even where a_T is tiny: digits10 wd0.03 has a_T 6e-18 and median c_l 1.017. In the K-FAC
metric the data part R is therefore not orthogonal to W_0. It has a large positive component along W_0, about the
size W_0 had at the start. One hypothesis, not tested: gradient training grows the directions of W_0 that the
network uses, and the K-FAC metric weights exactly those directions.

Two checks added in the repair (exploratory, R7; the SGD nets were retrained bit for bit):
- The finding is not an artefact of the metric. Against a placebo start W_0' (the init of seed + 1000), the
  median K-FAC projection is -0.14 to +0.14 in the 26 non-degenerate cells. Single placebo values scatter widely,
  though: the median of their absolute value is 0.11 to 1.76. So one layer's c_l is a noisy number.
- It holds in the K-FAC metric only. In the plain metric, <W, W_0> / |W_0|^2 stays close to a_T. On digits10 it is
  1.01 at a_T 1, 0.55 at a_T 0.5, 0.19 at a_T 0.1 and 0.05 at a_T 6e-18. Over all nets and hidden layers the
  median excess over a_T is +0.025.

HE3 stays not supported if "hidden layers" means layers 1-4 or all 6 layers: 1/27 cells pass either way.

`seedC` - `seedA` (no prediction). Full table in the log.
- digits10: WORKS at a_T >= 0.3 (+1.9 to +5.6), UNCLEAR at a_T 0.1 and 0.03, HURTS at wd0.01 (-15.8) and wd0.03
  (-41.6).
- planted: HURTS in all 9 cells (-3.7 to -11.1).
- global: HURTS in 8 cells (-6.0 to -14.4); wd0.03 FAILS (degenerate).

Projecting W on W_0 in the metric is not a good choice of the scalar in general.

### HE4 (practical): pick (decay, arm in {`kfac-W`, `seed`, `seedA`}) on val, compare with (decay 0, `seed`) on test
The pick is the highest mean val over tuning seeds 100-102 at rho 0.1, over the 9 SGD decays. Ties go to the
smaller decay, then to the arm order `kfac-W`, `seed`, `seedA`.

| task | pick (val) | default (wd0, `seed`) val | test pick / default | pick - default | mark | predicted |
|---|---|---|---|---|---|---|
| digits10 | (wd0.03, `kfac-W`) 0.9480; tied with (wd0.03, `seedA`), broken by arm order | 0.8942 | 0.952 / 0.895 | +5.7 [+4.1, +7.3] 10/10 | **WORKS** | WORKS |
| planted | (wd0, `seed`) 0.8906 = the default | 0.8906 | 0.885 / 0.885 | +0.0 [+0.0, +0.0] 0/10 | **FAILS** | UNCLEAR |
| global | (aT0.7, `kfac-W`) 0.9026 | 0.8927 | 0.894 / 0.894 | +0.1 [-0.3, +0.4] 7/10 | **FAILS** | UNCLEAR |

The digits10 result is as predicted, but the winning choice does not keep the seed. Training with strong decay
and compressing W itself in the K-FAC metric gives 0.952 at 10% of the values. On planted the val pick is the E7
default. On global the pick does not differ from it on test.

The picks are fragile, the marks are not (repair section, R5). Without tuning seed 100 the digits10 pick becomes
(wd0.01, `kfac-W`) and the global pick (wd0, `kfac-W`); planted's pick does not move. Over bootstrap seeds 0-19 of
the CI, the three HE4 marks do not change.

### HE5 (AdamW): Adv_SGD - Adv_Adam at lambda = 0, paired by seed
Adv = acc(`seed`) - acc(`kfac-W`), rho 0.1. Prediction: WORKS on digits10; no prediction elsewhere.

| task | dense SGD / Adam | Adv_SGD | Adv_Adam | Adv_SGD - Adv_Adam | mark |
|---|---|---|---|---|---|
| digits10 | 0.963 / 0.965 | +23.5 | +20.7 | +2.8 [-0.6, +6.2] 6/10 | **UNCLEAR** (predicted WORKS) |
| planted | 0.882 / 0.881 | +0.7 | +1.0 | -0.3 [-1.1, +0.5] 4/10 | UNCLEAR |
| global | 0.887 / 0.859 | -0.2 | -1.9 | +1.7 [+1.2, +2.3] 10/10 | WORKS |

90%-energy rank of Delta W at lambda 0 (relative; mean over final seeds and the 5 hidden layers, all 6 layers in
brackets):

| task | opt | Delta W plain | Delta W whitened | W plain | W whitened | Q |
|---|---|---|---|---|---|---|
| digits10 | SGD | 0.198 [0.279] | 0.074 [0.132] | 0.516 [0.570] | 0.090 [0.167] | 0.065 |
| digits10 | Adam | 0.232 [0.313] | 0.076 [0.132] | 0.515 [0.571] | 0.099 [0.183] | 0.0719 |
| planted | SGD | 0.294 [0.412] | 0.074 [0.229] | 0.547 [0.622] | 0.079 [0.232] | 0.368 |
| planted | Adam | 0.329 [0.441] | 0.061 [0.218] | 0.568 [0.640] | 0.087 [0.239] | 0.0481 |
| global | SGD | 0.314 [0.428] | 0.075 [0.229] | 0.507 [0.589] | 0.073 [0.228] | 0.805 |
| global | Adam | 0.426 [0.522] | 0.098 [0.248] | 0.541 [0.617] | 0.094 [0.245] | 0.508 |

**HE5: UNCLEAR on digits10, not as predicted.** Adam's Delta W is somewhat higher-rank in the plain metric on all
three tasks: 0.232 vs 0.198, 0.329 vs 0.294 and 0.426 vs 0.314. In the K-FAC-whitened metric, which the
truncation uses, the two are within 0.004 on digits10 and within 0.025 on the other tasks. At the SPEC's lr grid
the seed's advantage under Adam is about as large as under SGD on digits10 and planted. This reading depends on
the Adam lr, which sits at the grid edge (section 8). At lr 1e-2 (exploratory, repair section R6) Adam's dense test
rises to 0.971 on digits10 and 0.891 on global, from 0.965 and 0.859. Then Adv_Adam is +28.6 on digits10, larger
than SGD's +23.5 (difference -5.0 [-11.8, +1.0], UNCLEAR). On global it is -0.47 (difference +0.2 [+0.0, +0.5],
FAILS instead of WORKS). So global's HE5 WORKS does not survive a better-tuned Adam lr. The pre-registered
verdicts stand, because the SPEC fixed the grid.

## 4. Secondary and exploratory items (not pre-registered verdicts)

### 4.1 AdamW decay grid (HE1-HE3 under AdamW, secondary)
lr as picked. Final seeds; every net is finite and none collapsed.

| task | decay (a_T) | dense | Adv_A | `seedA` - `seed` | `seed` - `kfac-W` | median abs(c_l - a_T) |
|---|---|---|---|---|---|---|
| digits10 | aT1 (1) | 0.965 | +20.7 [+16.7, +25.0] WORKS | +0.0 FAILS (identical) | +20.7 WORKS | 0.235 |
| digits10 | aT0.7 (0.700) | 0.970 | +19.3 [+15.4, +23.0] WORKS | -3.3 [-5.1, -1.5] HURTS | +22.6 WORKS | 0.304 |
| digits10 | aT0.3 (0.301) | 0.971 | +5.7 [+2.1, +9.9] WORKS | +30.3 [+25.1, +35.8] WORKS | -24.6 HURTS | 0.320 |
| digits10 | aT0.03 (0.030) | 0.981 | +0.9 [+0.3, +1.7] WORKS | +43.6 [+38.3, +48.7] WORKS | -42.6 HURTS | 0.665 |
| planted | aT1 | 0.881 | +1.0 [+0.2, +1.7] WORKS | +0.0 FAILS | +1.0 WORKS | 0.077 |
| planted | aT0.7 | 0.895 | +0.7 [+0.1, +1.2] WORKS | +6.7 [+6.0, +7.4] WORKS | -6.0 HURTS | 0.148 |
| planted | aT0.3 | 0.908 | +0.1 [-0.3, +0.6] UNCLEAR | +24.0 [+22.3, +25.8] WORKS | -23.8 HURTS | 0.219 |
| planted | aT0.03 | 0.898 | +0.0 [-0.0, +0.0] FAILS | +15.9 [+12.6, +19.5] WORKS | -15.8 HURTS | 1.189 |
| global | aT1 | 0.859 | -1.9 [-2.6, -1.4] HURTS | +0.0 FAILS | -1.9 HURTS | 0.681 |
| global | aT0.7 | 0.870 | -1.4 [-1.7, -1.1] HURTS | +1.4 [+1.0, +1.8] WORKS | -2.8 HURTS | 0.726 |
| global | aT0.3 (0.299) | 0.880 | -0.3 [-0.5, -0.1] FAILS | +3.2 [+3.0, +3.6] WORKS | -3.5 HURTS | 0.853 |
| global | aT0.03 | 0.882 | -0.0 [-0.0, +0.0] FAILS | +3.0 [+2.4, +3.7] WORKS | -3.0 HURTS | 1.776 |

Read against the SPEC's rules:
- HE1 rules: supported on digits10 and planted. On global they fail (HURTS at a_T 1 and 0.7). At a_T = 1 that
  global HURTS is plain Adv, because `seedA` = `seed` there.
- HE2 rules: supported on planted and global. Not on digits10 (HURTS at a_T 0.7).
- HE3 rules: not supported (11 of 12 cells > 0.1; planted lambda 0 gives 0.077).

This grid depends on the Adam lr (exploratory, repair section R6). At lr 1e-2, one step past the SPEC grid, the
global HURTS cells at rho 0.1 and in int8 become FAILS (Adv_A -0.47 at a_T 1, -0.23 at a_T 0.7; int8 -0.45, -0.29).
At rho 0.05 two global cells stay HURTS (a_T 0.7 -2.32, a_T 0.3 -1.15), and digits10 at a_T 0.03 is HURTS (-1.33). On digits10 at lr 1e-2,
Adv_A is +28.6 at a_T 1 and +14.0 at a_T 0.7 (WORKS), but only +2.6 [-1.8, +7.1] at a_T 0.3 (UNCLEAR). The int8
cell at a_T 0.03 is HURTS there (-1.1 [-2.2, -0.1]). Dense test with decay is lower at lr 1e-2 than at 3e-3 on
digits10 (0.945 against 0.971 at a_T 0.3).

Under AdamW decay, plain `seed` collapses fast. Example: planted at a_T 0.3 scores 0.667 against `seedA` 0.907.
Decoupled decay plus Adam reaches a small a_T at higher dense accuracy than lambda 0 (digits10 0.981 at a_T 0.03;
planted 0.908 at a_T 0.3).

### 4.2 Other budgets, SGD (values protocol), means and marks; full CIs in the log

| decay | Adv_A rho 0.05: d10 / pl / gl | Adv_A rho 0.2: d10 / pl / gl | `seedA`-`seed` rho 0.05: d10 / pl / gl | `seedA`-`seed` rho 0.2: d10 / pl / gl |
|---|---|---|---|---|
| wd0 | +32.1 W / +4.3 W / -2.3 H | +0.8 W / -0.1 F / -0.1 F | 0 F / 0 F / 0 F | 0 F / 0 F / 0 F |
| aT0.9 | +29.7 W / +6.7 W / -2.7 H | +0.6 W / -0.2 F / -0.1 F | -7.1 H / -0.4 F / +0.7 W | +0.1 F / +0.1 F / +0.0 F |
| aT0.7 | +23.9 W / +5.1 W / -1.6 H | +0.4 U / -0.0 F / -0.1 F | -15.5 H / +2.3 W / +2.0 W | +0.6 W / +0.1 F / -0.0 F |
| aT0.5 | +11.0 W / +2.4 W / -1.1 H | +0.1 F / -0.1 F / +0.0 F | -24.0 H / +5.6 W / +3.3 W | +0.4 U / +0.3 U / +0.1 F |
| wd0.001 | +7.7 W / +2.3 W / -0.2 F | -0.0 F / -0.0 F / -0.0 F | -14.2 H / +9.4 W / +10.5 W | +0.6 W / +0.4 U / +0.0 F |
| aT0.1 | +1.6 W / +0.8 W / -0.1 F | +0.0 F / -0.0 F / -0.0 F | -7.2 H / +14.7 W / +8.8 W | +1.5 W / +0.1 F / +0.1 F |
| aT0.03 | +0.8 W / +0.1 F / +0.0 F | -0.0 F / -0.0 F / -0.0 F | -3.4 F / +16.8 W / +10.2 W | +3.9 W / +0.1 F / +0.3 F |
| wd0.01 | 0 F / 0 F / 0 F | 0 F / 0 F / 0 F | +5.6 U / +21.7 W / +10.2 W | +7.4 W / +0.0 F / +0.0 F |
| wd0.03 | 0 F / 0 F / 0 F | 0 F / 0 F / 0 F | +3.4 U / +15.4 W / 0 F | +5.8 W / +0.0 F / 0 F |

(W = WORKS, F = FAILS, U = UNCLEAR, H = HURTS; d10 = digits10, pl = planted, gl = global.)

At rho 0.05, Adv_A is HURTS on global in the four cells with a_T >= 0.5 (-1.1 to -2.7). The HE1(a) pattern holds
only at the primary rho 0.1. On digits10 at rho 0.05, `seed` beats `seedA` by up to 24.0 points at a_T 0.5, the
same direction as HE2 at rho 0.1 but larger. At rho 0.2, compressing W is nearly lossless on planted and global.
There every paired difference among `kfac-W`, `seed` and `seedA` has |mean| < 0.5 points (all FAILS or UNCLEAR).

### 4.3 Bytes protocol: int8 factors at beta = 0.05 (secondary)
SGD. Mean test of `kfac-W` / `seed` / `seedA` / `seedC`, and the marks of the paired differences:

| decay | digits10 | Adv_A, `seedA`-`seed` (digits10) | planted | Adv_A, `seedA`-`seed` (planted) | global | Adv_A, `seedA`-`seed` (global) |
|---|---|---|---|---|---|---|
| wd0 | .657/.895/.895/.915 | +23.8 W, 0 F | .879/.885/.885/.847 | +0.6 W, 0 F | .896/.894/.894/.757 | -0.2 F, 0 F |
| aT0.9 | .711/.917/.901/.920 | +19.0 W, -1.6 H | .883/.884/.887/.840 | +0.4 U, +0.2 F | .898/.892/.894/.746 | -0.5 F, +0.1 F |
| aT0.7 | .761/.939/.896/.932 | +13.4 W, -4.3 H | .882/.879/.887/.846 | +0.4 U, +0.8 W | .895/.889/.892/.761 | -0.2 F, +0.3 F |
| aT0.5 | .786/.927/.886/.937 | +9.9 W, -4.2 H | .887/.869/.889/.816 | +0.2 U, +2.0 W | .895/.890/.894/.758 | -0.2 F, +0.4 U |
| wd0.001 | .831/.891/.892/.934 | +6.1 W, +0.1 U | .888/.851/.886/.826 | -0.2 F, +3.5 W | .883/.854/.883/.744 | -0.0 F, +2.8 W |
| aT0.1 | .898/.786/.905/.920 | +0.7 U, +11.9 W | .881/.836/.881/.815 | +0.0 F, +4.5 W | .884/.864/.884/.754 | +0.0 F, +2.0 W |
| aT0.03 | .921/.739/.925/.904 | +0.4 U, +18.6 W | .880/.841/.880/.815 | +0.1 F, +3.9 W | .881/.862/.881/.788 | -0.0 F, +1.8 W |
| wd0.01 | .957/.635/.944/.787 | -1.2 H, +30.9 W | .842/.765/.842/.719 | +0.0 F, +7.8 W | .756/.719/.756/.680 | 0 F, +3.6 W |
| wd0.03 | .959/.525/.953/.536 | -0.6 H, +42.8 W | .668/.638/.668/.623 | 0 F, +3.0 W | .499/.499/.499/.499 | 0 F, 0 F |

The pattern is the same as in the values protocol, with one difference. On digits10 at decays 1e-2 and 3e-2,
`seedA` is HURTS against `kfac-W` (-1.2, -0.6), although the base a_T W_0 is negligible there.
- Checked (diagnostic): the greedy ranks of `seedA` and `kfac-W` agree in only 2/10 and 0/10 of those nets.
- Example, digits10 wd0.01 seed 0: `kfac-W` uses 4218 bytes. `seedA` may use only 4224 - 8 = 4216, so it takes
  [7, 5, 5, 5, 5, 6] instead of [8, 5, 5, 5, 5, 5].

The 8 seed bytes move the greedy allocation at the budget edge. The reviewer tested this directly: with the 8
seed bytes given back, `seedA`'s greedy ranks equal `kfac-W`'s in 20/20 of these nets (the reviewer's probe in
`verify/E8a_r1/`, printed by R8; I did not rerun it). The int8 `seedC` costs 32 bytes of overhead and otherwise
behaves as in the values protocol.

AdamW int8 (beta 0.05): Adv_A and `seedA` - `seed`, in a_T order 1, 0.7, 0.3, 0.03:

| task | Adv_A | `seedA` - `seed` |
|---|---|---|
| digits10 | +20.7 W, +19.3 W, +5.4 W, +1.4 W | 0 F, -2.9 H, +30.0 W, +43.0 W |
| planted | +1.1 W, +0.7 W, +0.1 U, -0.0 F | 0 F, +6.7 W, +24.5 W, +18.0 W |
| global | -2.1 H, -1.4 H, -0.3 F, +0.0 F | 0 F, +1.5 W, +3.3 W, +3.4 W |

### 4.4 Layer statistics (secondary; SGD, final seeds; mean over hidden layers)
Relative erank90 of Delta W / R / W in the plain metric:

| task | decay 0 | decay 3e-2 |
|---|---|---|
| digits10 | 0.198 / 0.198 / 0.516 | 0.518 / 0.088 / 0.088 |
| planted | 0.294 / 0.294 / 0.547 | 0.565 / 0.054 / 0.137 |
| global | 0.314 / 0.314 / 0.507 | (W ~ 0, degenerate) |

As decay grows, Delta W becomes nearly full rank (it carries -W_0). R stays as low rank as Delta W was at decay 0,
or lower, in every SGD cell except the degenerate global wd0.03. In the K-FAC-whitened metric, all three matrices
have relative erank90 between 0.047 and 0.093 in every SGD cell except three (corrected in the repair; R2):
- planted wd0.03 and global wd0.01, which contain collapsed nets (0.044 to 0.183);
- global wd0.03, which is degenerate.

The whitened spectra are concentrated whatever is subtracted. On digits10, |R|/|W| rises from 0.23 at decay 0 to
1.00 at decays 1e-2 and 3e-2. Per-cell values are in the log.

### 4.5 Figure
`figures/e8a_adv_vs_aT.png` plots Adv and Adv_A against a_T per task. SGD is filled and solid; AdamW is hollow and
dashed. SGD cells with a_T < 1e-3 are drawn at the left edge as triangles. The data are in
`figures/e8a_adv_vs_aT.csv`. It shows the main result: Adv (blue) falls far below 0 as a_T shrinks, while Adv_A
(orange) stays at or above about 0 except on global.

## 5. Costs
- Stored values per net (equal across arms at one rho; biases full, not counted):
  - digits10: 1994 / 3914 / 8468 values at rho 0.05 / 0.1 / 0.2, out of 21120 dense weight values;
  - planted and global: 1685 / 3305 / 7057, out of 17728.
- int8 budgets: 4224 bytes (digits10) and 3545 bytes (planted, global). Example, decay 0, seed 0, digits10:
  `kfac-W` 4192 bytes, `seed` and `seedA` 4172 (incl. 8 seed bytes), `seedC` 4196 (incl. 32).
- Leftover budget:
  - values protocol: 6084 rows, mean 37.04, max 68 values;
  - int8 protocol: 2028 rows, mean 46.73, max 128 bytes.

  No row is over budget (each run asserts it).
- Parameters per net: 5 x 64 MLP; 21120 + 330 biases (digits10), 17728 + 321 (planted, global).
- Compute:
  - 534 nets (351 SGD, 27 AdamW lr-tuning, 156 AdamW grid), 1,780,000 optimiser steps (batch 64);
  - 12.8 CPU-minutes of training and measurement (1 thread);
  - wall clock of the runs 15:45:31-15:52:23 with two processes;
  - plus the selftest (6 nets) and 102 pure-decay runs, each under 2 minutes.
  - Repair round 1 (exploratory, R9): 107 AdamW nets (324,000 steps, 2.3 CPU-minutes) and 270 retrained SGD nets
    (900,000 steps, 4.9 CPU-minutes), two processes, 16:22-16:27.

## 6. Divergences and failures
- **Diverged (non-finite): 0 nets.** Code errors: 0.
- **Collapsed (final seeds): 16 nets, kept**, the same nets as in E7a (the training is identical):
  - planted wd0.03: seeds 2, 6, 7, 9;
  - global wd0.01: seeds 0, 8;
  - global wd0.03: all 10.
- Tuning seeds collapsed on val: 6 (planted wd0.03 seeds 100 and 102; global wd0.01 seed 100; global wd0.03 seeds
  100-102). No new decay value and no AdamW net collapsed.
- Global wd0.03 is degenerate for every comparison: all arms sit at 0.499 and W is numerically 0.
- Check 1 misses in float32 (section 2): 3/24 SGD runs at decay 3e-2; all 27 AdamW runs with the SPEC formula.
- Repair runs (R6, R7): 0 code errors, 0 diverged, 0 collapsed AdamW nets at the edge lr (final and tuning
  seeds), 0 compression rows over budget. The 270 retrained SGD nets contain the same 16 collapsed nets as above.

## 7. Deviations from the SPEC
1. **AdamW a_T.** The arms use a_T = fl32(1 - eta lambda)^T, the factor torch's float32 AdamW applies, instead of
   (1 - eta lambda)^T. The SPEC value is recorded as `a_T_spec`; the two differ by at most 1.1e-4 relative.
   Reason: check 1 shows the float32 optimiser follows the rounded factor (error 2.0e-6) and not the exact one
   (1.1e-4).
2. **Check 1 not stopped on its float32 misses** (section 2). Float64 shows the recurrence and the optimiser calls
   are right to 1e-14, and those were the stated reasons to stop. The float32 misses are explained float
   rounding (AdamW factor; SGD at a_T = 6e-18) and float32 underflow (global decay 3e-2, a_T = 4.5e-46). Check 1
   was also run on a superset: all grid decays, all three AdamW lrs, float32 and float64, seed 0.
3. Weight decay acts on all parameters, biases included. This is E7a's training function for SGD and the
   `AdamW(model.parameters())` default. The biases start at 0, so a_T is unaffected.
4. AdamW lambda was rounded to 3 significant digits, as the SPEC prescribes for SGD. a_T is recorded exactly at
   the rounded lambda.
5. Tuning-seed rows have their test fields removed before writing.
6. E7a's `_measure` also computes uniform-allocation arms and exploratory rho 0.3 / 0.4 greedy arms. Those rows
   were not recorded, since they are not in the E8a SPEC. Only E7a's greedy `kfac-W` and `seed+kfac-dW` rows at
   rho 0.05 / 0.1 / 0.2 were kept.
7. Cells for "a_T >= 0.3" and "a_T <= 0.7" are selected by the nominal a_T: the grid target where there is one,
   else the exact a_T. Reason: rounding lambda moves the exact a_T by under 0.1%. For example, the AdamW aT0.7
   cell has a_T 0.70016, which the literal rule would drop from HE2's set. The primary SGD cell sets are the same
   under either rule. Under AdamW (secondary) this rule adds the aT0.7 cell to HE2, which turns digits10 from
   "supported" to "not supported". I fixed the rule after seeing the numbers, so I report both readings here.
8. HE3 is evaluated per (task, decay) over final seeds and hidden layers 0-4, and also pooled over tasks per decay
   id. The SPEC does not say which; the verdict is the same either way. c_l is rounded to fp32 in both protocols
   (the SPEC: "one fp32 number per layer").
9. Analysis edits after the runs, none changing a verdict:
   - the figure layout;
   - the line listing negative cells near the HURTS threshold;
   - the a_T < 1e-3 diagnostic;
   - the nominal-a_T rule (deviation 7).

   The mark function shows HURTS in place of FAILS when both apply; this was in the first version.
10. The AdamW lr tie rule (smaller lr on ties) is mine; no tie occurred. The HE4 tie on digits10 between
    (wd0.03, `kfac-W`) and (wd0.03, `seedA`), both val 0.9480, was broken by the SPEC's arm order.

## 8. What I could not do
- Nothing from the SPEC was cut. All primary and secondary items were run.
- The AdamW lr picks all sit at an edge of the SPEC's grid: 3e-3 for digits10 and global, 3e-4 for planted. A wider
  grid might give better Adam nets. HE5 and the AdamW tables use these picks. The repair tested one step past
  each edge (exploratory, R6; tuning-seed val decides, as in the SPEC). lr 1e-2 beats 3e-3 on digits10 (val
  0.9712 vs 0.9601) and on global (0.8911 vs 0.8644). lr 1e-4 does not beat 3e-4 on planted (0.8770 vs 0.8788).
  At lr 1e-2 the global HE5 reading and the global AdamW HURTS cells at rho 0.1 and in int8 change (at rho 0.05 two
  stay HURTS) (sections 3 and 4.1). A grid that
  contains its own optimum was not run.
- Global has no informative strong-decay point under SGD: at decay 3e-2 all nets collapse, as in E7a.
- No fresh-seed confirmation of the HE4 pick was run (the SPEC asks for none). The digits10 pick sits at the edge
  of the decay grid (3e-2, the largest).
- Small MLPs on three toy tasks only. Nothing was run on a GPU or on a real model.

## Summary

| test | question | verdict |
|---|---|---|
| Check 1 | W_T = a_T W_0 under pure decay | **failed as worded in float32** (SGD 21/24, AdamW with the SPEC formula 0/27); exact in float64 (all runs); the cause is float32 rounding, shown exactly (AdamW factor rounding, SGD at a_T <= 6e-18); continued, deviations 1-2 |
| Check 2 | E7a rows reproduced | passed, 120/120 for each required item |
| Check 3 | `seedA` = `seed` at a_T = 1 | passed, 312/312 |
| HE1 (primary) | `seedA` - `kfac-W`: never HURTS; WORKS on digits10 at a_T >= 0.3 | **supported** on digits10, planted and global |
| HE2 | `seedA` - `seed` WORKS at a_T <= 0.7 on every task | **not supported**: supported on planted only (digits10 HURTS at a_T 0.7 and 0.5) |
| HE3 | median abs(c_l - a_T) <= 0.1 at every decay | **not supported** (0.31-1.27 in 26 of 27 cells) |
| HE4 | val-picked (decay, arm) vs (0, `seed`) | digits10 **WORKS** +5.7 (as predicted; the pick is decay 3e-2 + `kfac-W`); planted **FAILS** (pick = default), global **FAILS** +0.1 (UNCLEAR predicted) |
| HE5 | Adv_SGD - Adv_Adam at lambda 0 | digits10 **UNCLEAR** +2.8 (WORKS predicted); planted UNCLEAR; global WORKS +1.7 (at the SPEC's lr grid; at Adam lr 1e-2, exploratory: digits10 -5.0 UNCLEAR, global +0.2 FAILS) |

**What E8a means for the owner's direction** (rewritten in repair round 1, issue B1). Under weight decay the
network still contains its seed, scaled by a number a_T that the recipe alone fixes.

At the primary setting (SGD, rho 0.1), storing a_T W_0 plus a K-FAC low-rank truncation of the rest is never
HURTS against compressing W. Its worst cell is -0.44 points (global, a_T 0.9). Outside that setting it can be
HURTS (R1):
- SGD at rho 0.05: global at a_T 1, 0.9, 0.7 and 0.5 (-2.3, -2.7, -1.6, -1.1);
- AdamW at the SPEC's lr grid: global at a_T 1 and 0.7 (-1.9, -1.4 at rho 0.1; -2.1, -1.4 in int8); global at
  a_T 0.7 and 0.3 at rho 0.05 (-2.2, -2.7); planted at a_T 1 at rho 0.2 (-0.5);
- int8 bytes protocol, SGD: digits10 at decays 1e-2 and 3e-2 (-1.2, -0.6), where the 8 seed bytes move the
  greedy allocation.

At AdamW lr 1e-2 (exploratory, R6), the global cells at rho 0.1 and in int8 are FAILS, not HURTS. At rho 0.05 two
global cells stay HURTS (a_T 0.7: -2.3; a_T 0.3: -1.2). At a_T 0.03 two digits10 cells become HURTS (int8 -1.1,
rho 0.05 -1.3).

At SGD rho 0.1 (HE2), `seedA` beats subtracting the full W_0 (WORKS) in every cell with a_T <= 0.1 on every task, except the
degenerate global wd0.03. On planted it also beats it in every cell from a_T 0.7 down. The planted wd0.03 cell is
UNCLEAR once its collapsed nets are left out. The size of the gain varies: +1.7 to +3.8 on global, +42.5 on
digits10 at decay 3e-2. At rho 0.05 this fails on digits10 (`seed` beats `seedA` by 7.2 points at a_T 0.1,
HURTS); at rho 0.2 the two are within 0.5 points on planted and global.

At rho 0.1 the gain over compressing W shrinks with a_T. On digits10 it is +23.5 at a_T 1, about +6 at a_T 0.3
(+6.3 under SGD, +5.7 under AdamW), about +1 at a_T 0.03 (+1.1, +0.9) and 0 below 1e-3. On planted it is at most
+0.7 under SGD and +1.0 under AdamW. On global there is no gain. In these nets the best single choice on digits10
was strong decay and no seed at all.

The scalar a_T is not the whole story. In the K-FAC metric the trained W keeps about 1 x W_0 even at a_T = 0.5,
and on digits10 subtracting the full W_0 compresses better there. In the plain metric W keeps about a_T x W_0
(exploratory, R7).

The SPEC's next step on HE1 being supported is real models trained with AdamW, where a_T is known from the
schedule. That needs a GPU and the owner's approval. Such a model would know a_T exactly. But HE3 shows that the
trained W can hold more of W_0 than a_T in the K-FAC metric. On the evidence here, at rho 0.1, the gain over compressing W is
largest where a_T is near 1 and falls to about +1 point at a_T 0.03 (digits10). On planted it is at most about 1
point, and on global there is none. At rho 0.05 the gains are larger (digits10 +32.1 at a_T 1, planted up to
+6.7), while global is HURTS at a_T >= 0.5. The AdamW results on these toy tasks also depend on the lr: at rho 0.1
and in int8, global is HURTS at the SPEC's lr grid and FAILS at lr 1e-2; at rho 0.05 it is HURTS at both lrs.

## Repair after review round 1

Review: `verify/E8a_r1/REVIEW.md`. The reviewer confirmed every verdict and every table number, and reran all 534
nets bit for bit. It found 2 blocking issues and 7 non-blocking ones. Both blocking issues are text errors, not
code or data errors. So no pre-registered run had to be redone, and no record was superseded or moved
(`results/superseded/` holds no E8a file). I applied the non-blocking wording fixes too. Two cheap exploratory runs
check items N2 and N3 with the builder's own code. **No verdict changed.**

### Commands, code identities, exit statuses
All from `code/` as `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -W ignore::UserWarning <script> <args>`.

| command | what it does | records | log | exit |
|---|---|---|---|---|
| `e8a_r1_run.py adamedge` | N2: AdamW one lr step past the SPEC grid (107 nets) | `results/e8a_r1_adamedge.jsonl` (1819 rows) | `logs/e8a_r1_adamedge.log` | 0, errors 0 |
| `e8a_r1_run.py proj digits10,planted,global` | N3: the 270 final-seed SGD nets retrained; projections of W on W_0 | `results/e8a_r1_proj.jsonl` (270 rows) | `logs/e8a_r1_proj.log` | 0, errors 0 |
| `e8a_r1_analyze.py` | every number of this section (R1-R9) | - | `logs/e8a_r1_analyze.log` | 0 |
| `e8a_analyze.py` (rerun, without `--fig`) | the original tables, on the unchanged records | - | `logs/e8a_analyze_r1rerun.log` | 0; identical to `logs/e8a_analyze.log` except the figure line |

- Run code identity of the repair runs: **e4d3e4a5bd824b92** (`e8a_run.py` and its imports, plus
  `e8a_r1_run.py`). The E8a run code itself is unchanged (b4b6731d1ee23902).
- Analysis identities: `e8a_r1_analyze.py` 9b1a75958caed10e; `e8a_analyze.py` unchanged (b6fa401744fab1ee). Both
  are printed at the top of `logs/e8a_r1_analyze.log`.
- No existing script, record, figure or protected file was edited. New files: the two scripts, the two record
  files and the logs above.

### Blocking issues
**B1. The closing paragraph overstated the conclusion. Confirmed.**
- R1 lists every `seedA` - `kfac-W` cell marked HURTS, in all 8 settings (SGD and AdamW; values protocol at rho
  0.05, 0.1, 0.2; int8 at beta 0.05):

  | setting | HURTS cells (mean) |
  |---|---|
  | SGD, rho 0.1 (primary) | none; lowest mean -0.44 (global aT0.9, FAILS) |
  | SGD, rho 0.05 | global wd0 -2.27, aT0.9 -2.73, aT0.7 -1.63, aT0.5 -1.10 |
  | SGD, rho 0.2 | none; lowest -0.21 |
  | SGD, int8 | digits10 wd0.01 -1.25, wd0.03 -0.64 |
  | AdamW, rho 0.1 | global aT1 -1.92, aT0.7 -1.37 |
  | AdamW, rho 0.05 | global aT0.7 -2.16, aT0.3 -2.74 (not reported before) |
  | AdamW, rho 0.2 | planted aT1 -0.51 (not reported before) |
  | AdamW, int8 | global aT1 -2.09, aT0.7 -1.43 |

  The three AdamW cells at rho 0.05 and 0.2 were in the records, but `e8a_analyze.py` prints AdamW only at rho 0.1
  and int8. They are reported here for the first time.
- What changed: the closing paragraph is rewritten. It now limits "never HURTS" to SGD at rho 0.1 and lists the
  HURTS cells. "It would recover the seed's share exactly" now reads "it would know a_T exactly", with the HE3
  caveat. "Would gain only where a_T is near 1" is replaced by the gains by a_T: digits10 +23.5 at a_T 1, +6.3
  (SGD) and +5.7 (AdamW) at a_T 0.3, +1.1 and +0.9 at a_T 0.03, 0 below 1e-3. The HE1 bullet of the short
  answer is limited to the primary setting in the same way.
- Cause: the paragraph generalised the primary table to the secondary settings.

**B2. Section 4.4 gave a wrong range. Confirmed.**
- R2 computes it. Over the 24 SGD cells without planted wd0.03, global wd0.01 and global wd0.03, the whitened
  relative erank90 of Delta W, R and W lies between **0.0473** (planted wd0.01, R; W also rounds to 0.047) and
  **0.0931** (digits10 aT0.9, W). The old lower end, 0.044, is planted wd0.03 R, an excluded cell. The old upper
  end, 0.090, missed 0.093.
- What changed: section 4.4 now says "between 0.047 and 0.093". The excluded collapsed-net cells span 0.044 to
  0.183. I also made the |R|/|W| sentence say that it refers to digits10. The qualitative claim stands.
- Cause: the range was read by eye from the per-cell table; no script printed it. R2 prints it now.

### Non-blocking issues
- **N1** (planted HE2 rests on a cell with collapsed nets). Applied in section 3, HE2. R3 reproduces the numbers:
  planted wd0.03 without its 4 collapsed nets +2.2 [-0.5, +5.0] 3/6 UNCLEAR; seed 7 contributes +9.8; global
  wd0.01 without its 2 collapsed nets +4.7 [+1.1, +10.1] 6/8 WORKS. HE1 marks do not change without them.
- **N2** (AdamW lr under-tuned). Reproduced with the builder's code, and extended to the full AdamW decay grid
  (R6). My nets equal the reviewer's: tuning-seed val 9/9, final dense test and Adv_Adam 20/20. Text changed in
  the short answer, HE5, section 4.1, section 8, the Summary and the closing paragraph. Results at the edge lr
  (final seeds, rho 0.1 unless int8; dense test at the SPEC-grid lr in brackets):

  | task, a_T | dense | Adv_A | `seedA` - `seed` | Adv | Adv_A, int8 |
  |---|---|---|---|---|---|
  | digits10, 1 | 0.971 (0.965) | +28.56 [+23.56, +34.31] WORKS | 0 FAILS | +28.56 WORKS | +29.22 WORKS |
  | digits10, 0.7 | 0.964 (0.970) | +14.00 [+8.92, +18.92] WORKS | -5.53 [-7.61, -3.56] HURTS | +19.53 WORKS | +13.58 WORKS |
  | digits10, 0.3 | 0.945 (0.971) | +2.58 [-1.78, +7.06] UNCLEAR | -2.94 UNCLEAR | +5.53 UNCLEAR | +2.83 UNCLEAR |
  | digits10, 0.03 | 0.962 (0.981) | -0.19 [-0.83, +0.53] UNCLEAR | +12.92 UNCLEAR | -13.11 FAILS | -1.06 [-2.17, -0.11] HURTS |
  | global, 1 | 0.891 (0.859) | -0.47 [-0.57, -0.35] FAILS | 0 FAILS | -0.47 FAILS | -0.45 FAILS |
  | global, 0.7 | 0.885 (0.870) | -0.23 [-0.42, -0.04] FAILS | +0.26 FAILS | -0.49 FAILS | -0.29 FAILS |
  | global, 0.3 | 0.886 (0.880) | -0.06 FAILS | +0.32 FAILS | -0.38 FAILS | +0.03 FAILS |
  | global, 0.03 | 0.881 (0.882) | +0.01 FAILS | +0.37 UNCLEAR | -0.36 FAILS | +0.03 FAILS |

  - lr picks on tuning-seed val: digits10 lr 1e-2 0.9712 vs 3e-3 0.9601; global 0.8911 vs 0.8644; planted lr
    1e-4 0.8770 vs 3e-4 0.8788 (planted keeps 3e-4, so it has no edge run on final seeds).
  - HE5 quantity at lr 1e-2: digits10 Adv_Adam +28.6, Adv_SGD - Adv_Adam -5.0 [-11.8, +1.0] 4/10 UNCLEAR;
    global Adv_Adam -0.5, +0.2 [+0.0, +0.5] 7/10 FAILS.
  - Reading: at the better lr the global AdamW HURTS cells at rho 0.1 and in int8 disappear (at rho 0.05 two stay), and so does global's HE5 WORKS. On digits10
    the AdamW picture gets worse for `seedA` with decay: dense test drops with decay at lr 1e-2, Adv_A at a_T 0.3
    is only UNCLEAR, and int8 at a_T 0.03 is HURTS. These are exploratory, post-hoc numbers from one extra lr.
- **N3** (c_l is specific to the K-FAC metric). Reproduced with the builder's trainer (R7). The 270 retrained
  SGD nets equal the E8a records: dense test 270/270, val 270/270, c_l 270/270. My per-cell medians of the K-FAC
  and plain projections equal the reviewer's in 27/27 cells. The placebo medians differ by at most 4.9e-8,
  because I round the placebo c to fp32 like c_l.

  | quantity (median over hidden layers 0-4 and final seeds) | digits10 at a_T 1 / 0.5 / 0.1 / 6e-18 |
  |---|---|
  | c_l, K-FAC metric, own W_0 (HE3) | 1.312 / 0.985 / 0.926 / 1.017 |
  | plain metric, own W_0: <W, W_0> / abs(W_0)^2 | 1.012 / 0.546 / 0.186 / 0.048 |
  | K-FAC metric, placebo W_0' (init of seed + 1000) | -0.022 / -0.015 / -0.037 / -0.001 |

  - Over the 26 non-degenerate SGD cells the median placebo projection is -0.142 to +0.138; the median of its
    absolute value is 0.108 to 1.765.
  - In the plain metric, the median of (projection - a_T) over all 270 nets and hidden layers is +0.025 (quartiles
    +0.008, +0.072). Per task: digits10 +0.048, planted +0.015, global +0.020.
  - HE3 under other hidden-layer sets: 1/27 cells pass with layers 1-4 and with all 6 layers, as with layers 0-4.
  - Text changed in the short answer (HE3), HE2, HE3 and the closing paragraph: "W keeps about 1 x W_0" is now
    said for the K-FAC metric only.
- **N4** (check 1 failed as worded). Applied in the short answer and the Summary. R4: SGD float32 21/24 runs pass,
  AdamW float32 with the SPEC formula 0/27 (worst 1.13e-4). Deviation 2 already gave the reason for continuing.
- **N5** (int8 seed bytes). Cited in section 4.3. R8 reads the reviewer's probe: with the 8 seed bytes given back,
  `seedA` has `kfac-W`'s ranks in 20/20 digits10 nets at decays 1e-2 and 3e-2 (with them: 2/20). I did not rerun
  it, because the whitened spectra it needs are not stored.
- **N6** (fragile picks). Reproduced (R5) and added to section 3, HE4. HE4 pick without tuning seed 100: digits10
  (wd0.01, `kfac-W`) val 0.9596; global (wd0, `kfac-W`) val 0.9058; planted unchanged. Over bootstrap seeds 0-19:
  no HE1 or HE2 cell changes its mark; HE4 marks are fixed (global CI upper 0.41 to 0.43); HE5 planted is
  UNCLEAR 18 times and FAILS 2 times; HE5 digits10 and global do not change.
- **N7** (nominal-a_T rule). No change needed. The reviewer found that the literal rule picks the same primary
  cells, as deviation 7 already states.

### Verdicts before and after the repair

| test | before | after |
|---|---|---|
| Check 1 | float32 misses explained; continued | unchanged; now stated as "failed as worded in float32" |
| Check 2 | passed | passed |
| Check 3 | passed | passed |
| HE1 (primary) | supported on digits10, planted, global | unchanged |
| HE2 | not supported (planted supported; digits10 and global not) | unchanged |
| HE3 | not supported | unchanged |
| HE4 | digits10 WORKS, planted FAILS, global FAILS | unchanged |
| HE5 | digits10 UNCLEAR, planted UNCLEAR, global WORKS | unchanged (exploratory at Adam lr 1e-2: digits10 UNCLEAR, global FAILS) |

### Deviations in the repair
- Both repair runs are exploratory and post-hoc, chosen after reading the review. They are not in the SPEC and
  enter no pre-registered table.
- The edge lr (1e-2, or 1e-4 for planted) follows the reviewer's one-step rule. It is not a new tuned grid. The
  edge lr was accepted on tuning-seed val only; final-seed test was read once per (task, a_T, seed) at that lr.
- The projection run retrains nets whose test accuracy was already read. Their test equals the stored value bit
  for bit, and no choice depends on it.
- R8 numbers are the reviewer's, read from `verify/E8a_r1/probes.jsonl` (read only), not reproduced by me.

### What I could not do
- Nothing was cut. N5 was not rerun (see above). No lr beyond one step past the SPEC grid was tried.

## Review round 2 (`verify/E8a_r2/REVIEW.md`), applied by the orchestrator
The round-2 reviewer confirmed the round-1 repair (2,723 of 2,723 rerun rows bit-equal; 1,812 numbers checked)
and every verdict. It found two blocking issues, both wording: sentences that state a rho-0.1 result without
naming the setting, where other budgets contradict them. The orchestrator recomputed the three edge-lr cells
from `results/e8a_r1_adamedge.jsonl` (AdamW lr 1e-2, rho 0.05, `seedA` - `kfac-W`): global a_T 0.7
-2.32 [-2.99, -1.65], global a_T 0.3 -1.15 [-1.57, -0.82], digits10 a_T 0.03 -1.33 [-3.69, -0.03], as reported.
- **B1.** "At AdamW lr 1e-2 the global AdamW cells are FAILS, not HURTS" held only at rho 0.1 and in int8. At
  rho 0.05 two global cells stay HURTS, and one more digits10 cell is HURTS. Fixed in the closing paragraph,
  section 4.1, section 8 and repair item N2.
- **B2.** In the closing paragraph, "`seedA` beats subtracting the full W_0 ... a_T <= 0.1" and "the gain over
  compressing W is largest where a_T is near 1 ... on global there is none" are rho-0.1 results. They now say so,
  with the rho-0.05 and rho-0.2 exceptions (digits10 a_T 0.1 at rho 0.05: `seed` beats `seedA` by 7.2, HURTS;
  rho 0.05 gains larger, global HURTS at a_T >= 0.5).
- Non-blocking items applied: two double-rounded numbers (0.98, 1.76) and "identical to `kfac-W`" now reads
  "the same test accuracy at rho 0.1 (60/60 nets)" (ranks differ in 4/60, and int8 is HURTS there). Not applied:
  NB3 (which cells the global plain-metric excess includes: +0.020 without the degenerate wd0.03 cell, +0.015
  with it) and NB4 (a code suggestion).
- No verdict changed.
