# RESULT E7a: when does keeping the seed pay? (regime sweep, SPEC_E7.md section E7a)

2026-12-24. CPU only, 1 thread, `nice -n 15`, Python `~/.venvs/orin/bin/python`, no downloads, no internet.
Every number below is printed by `code/e7a_analyze.py` (output: `logs/e7a_analyze.log`) from
`results/e7a_runs_*.jsonl`. Test accuracy, final seeds 0-9. No training setting was tuned (the setting is
the variable), so val was not used for any choice.

**Short answer.** HA1 is **contradicted**: across 13 training configurations per task, the advantage of
seed + update over compressing W (same K-FAC metric, same greedy allocator) did not shrink as W moved
further from W_0 (Spearman -0.28, +0.06, +0.61 on digits10, planted, global). HA2 (8 x steps): WORKS on digits10 and planted, FAILS on
global (degenerate: all global nets collapsed). HA3 (weight decay 3e-2): FAILS on all three tasks, as
predicted. The advantage is lost under weight decay (a controlled one-factor change; down to -42.5
points) and where greedy `kfac-W` is already lossless at the budget (headroom near 0: wide nets, and
planted / global at the recipe). Long training did not remove it.

## Symbols
- Layer l has weight W_l (m_l x n_l, outputs x inputs). W_0,l = its seeded random start (He-uniform,
  `common.MLP(..., seed=s)`); W_l = the trained weight; Delta W_l = W_l - W_0,l (written dW in tables).
- **R** = sum_l |Delta W_l|_F^2 / sum_l |W_0,l|_F^2 over all 6 layers (5 hidden + output). R of a
  configuration = mean over its non-diverged seeds.
- [M]_r = best rank-r approximation of M (truncated SVD).
- S_h, S_g = K-FAC moments (layer inputs; per-example output gradients) over the last 30% of steps.
  A = S_h^1/2, B = S_g^1/2, damping 0.01 x mean diagonal (as E6c, `e6c_kfac.sqrt_pair`).
- Arms: `svd-W` = [W]_r; `seed+svd-dW` = W_0 + [Delta W]_r; `kfac-W` = B^-1 [B W A]_r A^-1;
  `seed+kfac-dW` = W_0 + B^-1 [B Delta W A]_r A^-1.
- **rho** = rank fraction. Uniform arm: r_l = max(1, round(rho min(m_l, n_l))). **Budget** = sum_l
  r_l (m_l + n_l) stored fp32 values (bytes = 4 x values). Biases are stored in full and not counted. The
  seed of W_0 costs nothing.
- **Greedy** = E6d's rule (`e6d_alloc.greedy`, reused unchanged): every layer starts at rank 1; singular
  components are taken in order of sigma_k^2 / (m_l + n_l) until the budget is spent. sigma_k = singular
  values of B W A for `kfac-W`, of B Delta W A for `seed+kfac-dW`. Same budget as the uniform arm of the
  same net.
- **Adv** = 100 x (test acc of `seed+kfac-dW` greedy - test acc of `kfac-W` greedy) at rho = 0.1, in
  accuracy points, paired per seed.
- erank90(M) = number of singular values needed for 90% of |M|_F^2. srank(M) = |M|_F^2 / sigma_max^2.
  Tables give both divided by min(m, n), averaged over all 6 layers and over seeds.
- **headroom** = 100 x (full-net test acc - `kfac-W` greedy test acc at rho 0.1), points.
- Marks for a paired difference (common.paired_ci, 95% percentile bootstrap over seeds): **WORKS** if
  mean >= +0.5 and CI lower > 0; **FAILS** if CI upper < +0.5; **UNCLEAR** otherwise. Shown as
  mean [95% CI] wins/n.
- **Diverged** = non-finite weights, biases or K-FAC moments: recorded, counted, left out of the
  compression arms (SPEC rule). **Collapsed** = finite, but full test accuracy < chance + 0.10 (< 0.2 on
  digits10, < 0.6 on planted and global). Collapsed nets are kept, because the SPEC leaves out only
  diverged (NaN) runs.

## 1. Commands, code identities, exit statuses
Configurations per task: the recipe plus 3 other values in each of the four sweeps = 13. The recipe is
E6a's pick (width 64, weight decay 0): digits10 lr 0.03 / 4000 steps, planted 0.03 / 4000, global
0.1 / 2000. It belongs to all four sweeps and was trained once per seed. 13 x 3 tasks x 10 seeds = 390 nets.
Sweeps: steps x {0.25, 1, 4, 8}; lr {0.01, 0.03, 0.1, 0.3}; weight decay wd {0, 1e-3, 1e-2, 3e-2}
(`torch.optim.SGD(model.parameters(), lr, momentum=0.9, weight_decay=wd)`, coupled L2); width
{32, 64, 128, 256}. Config ids in tables: `steps4` = 4 x recipe steps, `lr0.1`, `wd0.01`, `w128`, etc.

All commands from `code/`. Sweep commands as
`OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -W ignore::UserWarning e7a_sweep.py <args>`
(the warning filter only hides PyTorch's full-backward-hook notice; the hooks are E6c's); the analysis as
`OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python e7a_analyze.py --fig`:

| command | log | exit |
|---|---|---|
| `e7a_sweep.py recipe digits10,planted,global recipe 0,1,2` | `logs/e7a_recipe_check.log` | 0 |
| `e7a_sweep.py recipe digits10,planted,global recipe 3,4,5,6,7,8,9` | `logs/e7a_partA.log` | 0 |
| `e7a_sweep.py a digits10 steps0.25,lr0.01,lr0.1,lr0.3,wd0.001,wd0.01,wd0.03,w32,w128` | `logs/e7a_partA.log` | 0 |
| `e7a_sweep.py a planted steps0.25,lr0.01,lr0.1,lr0.3,wd0.001,wd0.01,wd0.03,w32,w128` | `logs/e7a_partA.log` | 0 |
| `e7a_sweep.py a global steps0.25,lr0.01,lr0.03,lr0.3,wd0.001,wd0.01,wd0.03,w32,w128` | `logs/e7a_partA.log` | 0 |
| `e7a_sweep.py b digits10,planted,global steps4,steps8,w256` (second process, in parallel) | `logs/e7a_partB.log` | 0 |
| `e7a_analyze.py --fig` | `logs/e7a_analyze.log` | 0 |

- Code identity (Recorder `code` field = sha256 of `e7a_sweep.py`, `common.py`, `e6c_kfac.py`,
  `e6d_alloc.py`): **f55594cf0d711a0d** in every row; recomputed after the runs, unchanged.
- Analysis script identity (`common.code_identity` of `e7a_analyze.py`): aade27fba7f47201. A rerun gave
  a byte-identical log.
- Records: `results/e7a_runs_recipe.jsonl` (30 nets), `results/e7a_runs_a.jsonl` (270),
  `results/e7a_runs_b.jsonl` (90): 390 net rows and 8074 compression rows, 8464 rows in all. No row was
  moved or deleted; nothing was superseded. Code errors: 0.
- Figure: `figures/e7a_adv_vs_R.png`, data in `figures/e7a_adv_vs_R.csv`.

## 2. Built-in reproduction check
My training function `train_record_wd` (in `e7a_sweep.py`) is `e6c_kfac.train_record` with the optimizer
built as SGD(momentum 0.9, weight_decay=wd) and passed to `common.sgd_steps`. At the recipe (wd 0, width
64), exact float equality of the recorded accuracies:

| check | equal |
|---|---|
| full test accuracy vs E6c `full` rows, seeds 0-2 (required) | 9/9 |
| `seed+kfac-dW` uniform rho 0.1 vs E6c, seeds 0-2 (required) | 9/9 |
| greedy `seed+kfac-dW` rho 0.1 vs E6d `kfac-greedy`: test accuracy (required) | 30/30 |
| same: ranks and budget | 30/30 |
| full test, seeds 3-9; `seed+kfac-dW` uniform rho 0.1, seeds 3-9 | 21/21; 21/21 |
| greedy rho 0.05 vs E6d: test; ranks and budget | 30/30; 30/30 |
| other E6c cells (`svd`, `kfac`, `seed+kfac-dW` at the other rho) | 240/240 |
| not required: `seed+svd-dW` (fp64) vs E6a `seed+lr-dW` (fp32 arithmetic) | 89/90 (one cell differs by 0.00005 = one test example in 20,000) |

**The check passed.**

## 3. Pre-registered hypotheses (primary first)

### HA1 (primary): Spearman(Adv, R) over configurations
One point per configuration (mean over seeds), the four sweeps pooled per task, the recipe counted once.

| task | configurations | Spearman(Adv, R) | <= -0.5 | > 0 |
|---|---|---|---|---|
| digits10 | 13 | -0.280 | no | no |
| planted | 13 | +0.060 | no | yes |
| global | 13 | +0.610 | no | yes |

**HA1: contradicted** (rule: > 0 in 2 of 3 tasks; here 0 tasks <= -0.5 and 2 tasks > 0). The planted
value is close to zero. Configurations that moved W further from W_0 did not show a smaller advantage of
seed + update over compressing W in the same metric with the same allocator.

Robustness, not used for the verdict:
- Seed bootstrap (secondary; not in the SPEC, written into the analysis script before the results were
  seen; seeds resampled jointly across configurations, 2000 draws), 95% intervals: digits10
  [-0.357, -0.175], planted [-0.126, +0.181], global [+0.403, +0.714]. The share of draws at <= -0.5 was
  0.00 (rounded) in every task.
- Post hoc (added after seeing the results): (a) leaving out the collapsed nets as well: -0.210 (12
  configurations), +0.133 (12), +0.285 (10); (b) median R instead of the mean: -0.280, +0.033, +0.621.
  Same pattern, no task at <= -0.5.

### HA2: Adv at steps x 8 (no prediction was registered)

| task | full test | R | seed+kfac-dW greedy | kfac-W greedy | Adv mean [CI] wins/n | mark |
|---|---|---|---|---|---|---|
| digits10 | 0.965 | 0.0682 | 0.886 | 0.657 | +22.9 [+18.9, +25.8] 10/10 | **WORKS** |
| planted | 0.879 | 1.91 | 0.861 | 0.839 | +2.3 [+0.5, +4.0] 8/10 | **WORKS** |
| global | 0.504 | 1.62e+06 | 0.505 | 0.505 | +0.0 [+0.0, +0.0] 1/10 | **FAILS** |

The global FAILS is degenerate. All 10 global nets at 8 x steps (16,000 steps at lr 0.1) blew up to
chance (full test 0.504) with finite but huge weights (R up to 1.3e7). Both arms then equal a chance-level
net. It says nothing about the seed.

### HA3: Adv at weight decay 3e-2 (prediction: FAILS)

| task | full test | R | seed+kfac-dW greedy | kfac-W greedy | Adv mean [CI] wins/n | mark |
|---|---|---|---|---|---|---|
| digits10 | 0.966 | 0.971 | 0.527 | 0.952 | -42.5 [-47.1, -38.2] 0/10 | **FAILS** |
| planted | 0.668 | 0.996 | 0.645 | 0.668 | -2.3 [-4.8, -0.1] 3/10 | **FAILS** |
| global | 0.499 | 1 | 0.499 | 0.499 | +0.0 [+0.0, +0.0] 0/10 | **FAILS** |

**HA3: FAILS on all three tasks, as predicted.** On digits10 the full net still works (0.966) and the
seed is now a large handicap: compressing W keeps 0.952, seed + update keeps 0.527. On planted 4 of 10
nets collapsed. On global all 10 collapsed to chance (0.499), so that FAILS is degenerate.

## 4. Secondary and exploratory items

### 4.1 Per configuration (secondary)
Adv per configuration with its own mark (not pre-registered as hypotheses; shown for reading the sweep).

| task | config | sweep | nets ok / NaN | full test | R | erank90(dW)/min | erank90(W)/min | headroom | Adv rho 0.1 mean [CI] wins/n | mark |
|---|---|---|---|---|---|---|---|---|---|---|
| digits10 | steps0.25 | steps | 10 / 0 | 0.962 | 0.063 | 0.276 | 0.570 | +32.9 | +25.5 [+20.6, +29.8] 10/10 | WORKS |
| digits10 | recipe | all four | 10 / 0 | 0.963 | 0.065 | 0.279 | 0.570 | +30.3 | +23.5 [+19.7, +26.4] 10/10 | WORKS |
| digits10 | steps4 | steps | 10 / 0 | 0.965 | 0.0671 | 0.278 | 0.569 | +32.8 | +25.4 [+22.6, +28.0] 10/10 | WORKS |
| digits10 | steps8 | steps | 10 / 0 | 0.965 | 0.0682 | 0.277 | 0.569 | +30.8 | +22.9 [+18.9, +25.8] 10/10 | WORKS |
| digits10 | lr0.01 | lr | 10 / 0 | 0.958 | 0.0308 | 0.253 | 0.574 | +27.8 | +22.2 [+19.0, +25.5] 10/10 | WORKS |
| digits10 | lr0.1 | lr | 4 / 6 | 0.740 | 3.32e+03 | 0.250 | 0.399 | +48.3 | +17.2 [+5.4, +28.9] 3/4 | WORKS |
| digits10 | lr0.3 | lr | 3 / 7 | 0.090 | 8.78e+21 | 0.118 | 0.144 | +0.0 | +0.0 [+0.0, +0.0] 0/3 | FAILS |
| digits10 | wd0.001 | wd | 10 / 0 | 0.979 | 0.468 | 0.569 | 0.465 | +14.9 | +6.0 [+2.1, +11.0] 8/10 | WORKS |
| digits10 | wd0.01 | wd | 10 / 0 | 0.976 | 0.945 | 0.568 | 0.153 | +3.1 | -31.2 [-33.3, -29.2] 0/10 | FAILS |
| digits10 | wd0.03 | wd | 10 / 0 | 0.966 | 0.971 | 0.572 | 0.140 | +1.4 | -42.5 [-47.1, -38.2] 0/10 | FAILS |
| digits10 | w32 | width | 10 / 0 | 0.962 | 0.144 | 0.347 | 0.592 | +74.1 | +38.8 [+33.4, +44.2] 10/10 | WORKS |
| digits10 | w128 | width | 10 / 0 | 0.971 | 0.0316 | 0.250 | 0.604 | +1.7 | +1.2 [+0.5, +1.9] 8/10 | WORKS |
| digits10 | w256 | width | 10 / 0 | 0.971 | 0.0178 | 0.235 | 0.618 | -0.2 | -0.2 [-0.5, +0.0] 2/10 | FAILS |
| planted | steps0.25 | steps | 10 / 0 | 0.883 | 0.143 | 0.310 | 0.629 | +0.1 | -0.0 [-0.6, +0.5] 7/10 | FAILS |
| planted | recipe | all four | 10 / 0 | 0.882 | 0.368 | 0.412 | 0.622 | +0.4 | +0.7 [+0.2, +1.1] 8/10 | WORKS |
| planted | steps4 | steps | 10 / 0 | 0.869 | 1.6 | 0.523 | 0.614 | +1.1 | +1.8 [+0.6, +3.3] 8/10 | WORKS |
| planted | steps8 | steps | 10 / 0 | 0.879 | 1.91 | 0.530 | 0.611 | +4.1 | +2.3 [+0.5, +4.0] 8/10 | WORKS |
| planted | lr0.01 | lr | 10 / 0 | 0.875 | 0.112 | 0.435 | 0.636 | +1.4 | +2.0 [+0.9, +3.2] 9/10 | WORKS |
| planted | lr0.1 | lr | 9 / 1 | 0.677 | 2.9 | 0.277 | 0.491 | -0.0 | -0.0 [-0.1, +0.0] 3/9 | FAILS |
| planted | lr0.3 | lr | 2 / 8 | 0.500 | 216 | 0.227 | 0.249 | +0.0 | +0.0 [+0.0, +0.0] 0/2 | FAILS |
| planted | wd0.001 | wd | 10 / 0 | 0.884 | 0.548 | 0.630 | 0.562 | -0.3 | -3.6 [-4.8, -2.5] 0/10 | FAILS |
| planted | wd0.01 | wd | 10 / 0 | 0.843 | 0.988 | 0.637 | 0.224 | +0.0 | -7.1 [-12.2, -2.5] 2/10 | FAILS |
| planted | wd0.03 | wd | 10 / 0 | 0.668 | 0.996 | 0.638 | 0.281 | +0.0 | -2.3 [-4.8, -0.1] 3/10 | FAILS |
| planted | w32 | width | 10 / 0 | 0.895 | 0.579 | 0.414 | 0.599 | +10.2 | +5.6 [+2.5, +8.8] 8/10 | WORKS |
| planted | w128 | width | 10 / 0 | 0.868 | 0.259 | 0.392 | 0.633 | -0.9 | -0.2 [-0.3, -0.1] 3/10 | FAILS |
| planted | w256 | width | 10 / 0 | 0.864 | 0.22 | 0.330 | 0.633 | -0.7 | -0.2 [-0.3, -0.1] 2/10 | FAILS |
| global | steps0.25 | steps | 10 / 0 | 0.885 | 0.257 | 0.387 | 0.605 | -0.8 | -0.8 [-1.0, -0.6] 0/10 | FAILS |
| global | recipe | all four | 10 / 0 | 0.887 | 0.805 | 0.428 | 0.589 | -0.9 | -0.2 [-0.4, +0.0] 2/10 | FAILS |
| global | steps4 | steps | 10 / 0 | 0.834 | 4.04 | 0.478 | 0.560 | -1.1 | +0.4 [-0.2, +1.4] 4/10 | UNCLEAR |
| global | steps8 | steps | 10 / 0 | 0.504 | 1.62e+06 | 0.344 | 0.367 | -0.1 | +0.0 [+0.0, +0.0] 1/10 | FAILS |
| global | lr0.01 | lr | 10 / 0 | 0.848 | 0.0822 | 0.463 | 0.635 | -2.3 | -2.8 [-3.1, -2.3] 0/10 | FAILS |
| global | lr0.03 | lr | 10 / 0 | 0.870 | 0.242 | 0.474 | 0.623 | -2.4 | -1.7 [-2.0, -1.4] 0/10 | FAILS |
| global | lr0.3 | lr | 9 / 1 | 0.500 | 1.46e+23 | 0.272 | 0.316 | +0.0 | -0.0 [-0.0, +0.0] 0/9 | FAILS |
| global | wd0.001 | wd | 10 / 0 | 0.881 | 0.824 | 0.634 | 0.449 | -0.2 | -2.7 [-5.7, -0.6] 1/10 | FAILS |
| global | wd0.01 | wd | 10 / 0 | 0.756 | 0.982 | 0.638 | 0.299 | +0.0 | -3.8 [-8.3, -0.7] 1/10 | FAILS |
| global | wd0.03 | wd | 10 / 0 | 0.499 | 1 | 0.638 | 0.627 | +0.0 | +0.0 [+0.0, +0.0] 0/10 | FAILS |
| global | w32 | width | 10 / 0 | 0.899 | 1.33 | 0.406 | 0.548 | +0.8 | -0.7 [-2.8, +1.8] 3/10 | UNCLEAR |
| global | w128 | width | 10 / 0 | 0.875 | 0.543 | 0.427 | 0.612 | -0.5 | -0.0 [-0.1, +0.1] 5/10 | FAILS |
| global | w256 | width | 10 / 0 | 0.864 | 0.359 | 0.393 | 0.626 | -0.5 | -0.0 [-0.1, +0.0] 4/10 | FAILS |

What the table shows (descriptive):
- **Steps.** On digits10, R barely changes with training length (0.063 at 0.25 x, 0.068 at 8 x) and Adv
  stays between +22.9 and +25.5. On planted, R grows from 0.143 to 1.91 and Adv grows from -0.0 to +2.3.
  On global, R grows from 0.257 to 4.04 at 4 x (Adv -0.8 to +0.4); 8 x collapses. Longer training did not
  shrink the advantage in this test bed. The relative erank90 of dW does grow with steps on planted (0.310
  to 0.530) and global (0.387 to 0.478), as ReLoRA's caution says, but it stays below that of W.
- **Weight decay.** Adv is negative at wd 1e-3 and 1e-2 on planted (-3.6, -7.1) and global (-2.7, -3.8),
  at wd 3e-2 on planted (-2.3; global's nets are at chance there, +0.0), and at wd >= 1e-2 on digits10
  (-31.2, -42.5; at wd 1e-3 still +6.0). R goes to about 1: decay erases W_0. The relative erank90 of dW rises (digits10: 0.279
  at wd 0, 0.572 at wd 3e-2) while that of W falls (0.570 to 0.140). Under decay, W becomes low rank and
  dW = W - W_0 carries the full-rank random start.
- **Width.** On digits10, Adv falls from +38.8 (w32) to +1.2 (w128) and -0.2 (w256) while R falls from
  0.144 to 0.0178. The headroom falls from +74.1 to -0.2: at width >= 128 the rho 0.1 budget is enough for
  greedy `kfac-W` to match the full net, so the seed has nothing left to win. Planted and global at width
  >= 128: Adv between -0.2 and 0.0.
- **Learning rate.** lr >= 0.1 often diverged or collapsed (section 6). Survivors had large R and Adv
  near 0, except digits10 lr 0.1 (+17.2 over 4 surviving seeds).
- **Ceiling (arithmetic).** Adv = headroom - (full - `seed+kfac-dW` greedy). `seed+kfac-dW` greedy rarely
  exceeds the full net, so Adv is at most about the headroom. At the recipe the headroom is +30.3
  (digits10), +0.4 (planted), -0.9 (global) points: on planted and global, greedy compression of W in the
  K-FAC metric is already lossless at rho 0.1. *Hypothesis (not tested):* at rho 0.1 the rank correlation
  with R mostly tracks where this ceiling sits, not how far W moved.

### 4.2 Other advantages against R (secondary)
Spearman over configurations (mean over seeds), same pooling as HA1:

| task | greedy rho 0.05 | greedy rho 0.2 | uniform kfac rho 0.1 (seed+kfac-dW - kfac-W) | uniform svd rho 0.1 (seed+svd-dW - svd-W) |
|---|---|---|---|---|
| digits10 | -0.637 | -0.456 | -0.901 | -0.852 |
| planted | -0.346 | +0.780 | -0.780 | -0.747 |
| global | +0.093 | +0.798 | -0.671 | -0.566 |

With **uniform** allocation (the E6a / E6c baseline), the advantage does fall as R grows, on all three
tasks; this also holds without the collapsed nets (post hoc: -0.909, -0.748, -0.697). With **greedy**
allocation it does not, except at rho 0.05 on digits10. So "the seed's advantage shrinks as W moves away
from W_0" depends on the baseline. It holds against a uniform low-rank W. It does not hold against W
compressed in the K-FAC metric with greedy allocation, which is already close to the seed arm on planted
and global.

Per-configuration means of all six arms at rho 0.05, 0.1 and 0.2, and the paired CIs behind this table,
are in `logs/e7a_analyze.log`. Example, recipe at rho 0.1 (uniform svd-W / seed+svd-dW / kfac-W /
seed+kfac-dW; greedy kfac-W / seed+kfac-dW): digits10 0.129 / 0.854 / 0.205 / 0.869; 0.660 / 0.895.
Planted 0.566 / 0.678 / 0.596 / 0.727; 0.878 / 0.885. Global 0.734 / 0.766 / 0.756 / 0.770; 0.896 / 0.894.
Greedy allocation lifts `kfac-W` far more (+45.4, +28.2, +14.0 points) than it lifts `seed+kfac-dW`
(+2.6, +15.8, +12.4).

### 4.3 Whitened spectra and stable ranks (secondary)
Mean relative erank90 of the whitened matrices at the recipe, B W A vs B dW A: digits10 0.167 vs 0.132;
planted 0.233 vs 0.229; global 0.228 vs 0.229. In the K-FAC metric, W and dW have about the same
effective rank on planted and global, and W is higher on digits10, where Adv is large. This is a
description, not an explanation: on digits10 at wd 3e-2 the two are equal (0.119 vs 0.118) while Adv is
-42.5. Stable ranks (relative): at the recipe srank(W) / srank(dW) = 0.323 / 0.128 (digits10),
0.357 / 0.238 (planted), 0.311 / 0.244 (global); weight decay raises srank(dW) to 0.31-0.42. Full table
in the log.

### 4.4 Exploratory: the rho at which the greedy arms cross
Crossing = the rho where mean Adv first reaches <= 0, by linear interpolation over rho 0.05, 0.1, 0.2 and
the exploratory rho 0.3, 0.4 (extra rows, greedy arms only, marked `explore`). Means only, no CI; near-zero
means make the crossing point noisy.
- digits10: no crossing up to 0.4 in 7 of 13 configurations (all four steps settings, lr 0.01, w32, w128).
  w256 crosses at 0.092, wd 1e-3 at 0.191, lr 0.1 at 0.300. wd 1e-2, wd 3e-2 and lr 0.3 (chance) are
  already <= 0 at 0.05.
- planted: crosses between 0.094 and 0.292 in 6 configurations (steps 0.25 x 0.100, recipe 0.187, steps
  4 x 0.292, lr 0.01 0.179, w32 0.234, w128 0.094). Steps 8 x: no crossing up to 0.4 (Adv +6.9, +2.3,
  +0.6, +0.1, +0.0). The other 6 (all three decays, lr 0.1, lr 0.3, w256) are already <= 0 at 0.05.
- global: greedy `kfac-W` is level or ahead already at rho 0.05 in 9 of 13 configurations. The other 4
  cross between 0.051 and 0.165 (lr 0.01 0.051, w256 0.059, lr 0.3 0.071, steps 8 x 0.165; the last two
  are chance-level nets).

### 4.5 Exploratory: Adv against the 90%-energy rank
Spearman over configurations of Adv with the mean relative erank90 of dW: +0.033 (digits10), -0.214
(planted), -0.302 (global); with that of W: +0.413, +0.341, -0.011. Weak and inconsistent in sign; no clear
relation.

## 5. Costs
Stored values per net (equal across arms at one rho; bytes = 4 x values; biases full and not counted).
Fraction of the dense weight values in brackets.

| task | width | dense weight values | biases | rho 0.05 | rho 0.1 | rho 0.2 | mean greedy leftover at rho 0.1 (seed+kfac-dW / kfac-W) |
|---|---|---|---|---|---|---|---|
| digits10 | 32 | 6464 | 170 | 746 (0.115) | 1098 (0.170) | 2196 (0.340) | 13.6 / 13.6 |
| digits10 | 64 | 21120 | 330 | 1994 (0.094) | 3914 (0.185) | 8468 (0.401) | 35.6 / 30.2 |
| digits10 | 128 | 75008 | 650 | 6858 (0.091) | 14602 (0.195) | 29396 (0.392) | 42.0 / 71.6 |
| digits10 | 256 | 281088 | 1290 | 27850 (0.099) | 55434 (0.197) | 109140 (0.388) | 95.2 / 131.2 |
| planted | 32 | 4768 | 161 | 597 (0.125) | 905 (0.190) | 1777 (0.373) | 40.8 / 38.4 |
| planted | 64 | 17728 | 321 | 1685 (0.095) | 3305 (0.186) | 7057 (0.398) | 31.2 / 32.0 |
| planted | 128 | 68224 | 641 | 6421 (0.094) | 13737 (0.201) | 27345 (0.401) | 52.0 / 152.0 |
| planted | 256 | 267520 | 1281 | 27157 (0.102) | 54057 (0.202) | 105809 (0.396) | 152.0 / 152.0 |
| global | 32 | 4768 | 161 | 597 (0.125) | 905 (0.190) | 1777 (0.373) | 32.4 / 24.0 |
| global | 64 | 17728 | 321 | 1685 (0.095) | 3305 (0.186) | 7057 (0.398) | 32.8 / 24.4 |
| global | 128 | 68224 | 641 | 6421 (0.094) | 13737 (0.201) | 27345 (0.401) | 152.0 / 152.0 |
| global | 256 | 267520 | 1281 | 27157 (0.102) | 54057 (0.202) | 105809 (0.396) | 152.0 / 152.0 |

Every compression row satisfies stored <= budget. Leftover over all compression rows: at most 388 values,
mean 26.48. Compute: 390 nets, 2,225,000 SGD steps (batch 64), 27.2 CPU-minutes of training and
measurement (1 thread); wall clock about 17 minutes with two processes (first row 09:44:09, last 10:01:05).

## 6. Divergences and failures
- **Diverged (non-finite), 23 nets, all at lr >= 0.1**, all with a non-finite training loss: digits10
  lr 0.1 seeds 1, 2, 4, 5, 6, 7; digits10 lr 0.3 seeds 0, 1, 4, 5, 6, 7, 9; planted lr 0.1 seed 0;
  planted lr 0.3 seeds 0, 2, 3, 4, 6, 7, 8, 9; global lr 0.3 seed 5. They are left out of the compression
  arms, so those configurations use fewer seeds (digits10 lr 0.1 n = 4, lr 0.3 n = 3; planted lr 0.1
  n = 9, lr 0.3 n = 2; global lr 0.3 n = 9).
- **Collapsed (finite, full test < chance + 0.10), 47 nets, kept**: digits10 lr 0.1 seed 9; digits10
  lr 0.3 seeds 2, 3, 8; planted lr 0.1 seeds 2, 6, 7, 8, 9; planted lr 0.3 seeds 1, 5; planted wd 3e-2
  seeds 2, 6, 7, 9; global steps 4 x seed 4; global steps 8 x all 10; global lr 0.3 all 9 survivors;
  global wd 1e-2 seeds 0, 8; global wd 3e-2 all 10. In collapsed nets both greedy arms sit at chance, so
  their Adv is about 0. Because of these, HA2 and HA3 have no informative test on global.
- Some configuration means of R are dominated by blown-up seeds (digits10 lr 0.3: 8.8e21; global lr 0.3:
  1.5e23). Spearman uses only the ranks, and the median-R check in section 3 gives the same pattern.
- Code errors: 0.

## 7. Deviations from the SPEC
1. Weight decay is applied to all parameters, biases included (the PyTorch default for
   `SGD(model.parameters(), weight_decay=wd)`, which the task brief prescribed). The SPEC says "coupled
   L2" and does not name the parameters.
2. The reproduction check covers seeds 0-9, not only seeds 0-2 (a superset; all equal).
3. Exploratory extra rho 0.3 and 0.4 for the two greedy arms only, to locate the crossing point. These rows
   carry `explore: true` and enter no hypothesis.
4. Divergence also counts non-finite K-FAC moments, not only NaN weights. In practice all 23 diverged
   nets also had a non-finite training loss.
5. The greedy cost is counted in stored values (m + n), not bytes 4(m + n). The two are proportional, so
   the order and the allocation are identical; this is E6d's code, reused.
6. Added after seeing the results, and labelled: the headroom column, the collapsed-net and median-R
   sensitivity checks, and the uniform-arm check without collapsed nets. None of them changes a verdict.

## 8. What I could not do
- Nothing primary or secondary from the SPEC was cut.
- Global has no informative long-training or strong-decay point: its nets collapse at 8 x steps (lr 0.1)
  and at wd 3e-2. A lower lr for long training would be a different, two-factor configuration; it was not
  run.
- The crossing analysis uses means only (no CI).
- Stored bytes beyond fp32 values (quantised factors, indices) and fine-tuning are E7b's questions, not
  tested here.

## Summary

| test | question | verdict |
|---|---|---|
| HA1 (primary) | Spearman(Adv, R) <= -0.5 in >= 2 of 3 tasks? | **contradicted** (-0.28, +0.06, +0.61) |
| HA2 | Adv at 8 x steps | WORKS digits10 (+22.9), WORKS planted (+2.3), FAILS global (degenerate: nets at chance) |
| HA3 | Adv at weight decay 3e-2 (predicted FAILS) | FAILS on all three (-42.5, -2.3, +0.0; global degenerate) |

In this test bed the seed + update form paid only at a budget where compressing W, even in the K-FAC
metric with greedy allocation, still loses accuracy, and never under weight decay >= 1e-2 (nor under any
decay on planted and global). That was digits10 at width <= 128 and wd <= 1e-3 (Adv +1.2 to +38.8) and,
by small margins, planted at width 32, lr 0.01, the recipe and long training (+0.7 to +5.6). Weight decay
reversed the advantage. On the recipe nets (the E6a nets, reproduced
exactly), the uniform plain-SVD comparison gives +72.4, +11.2, +3.2 points (uniform-allocation table in
`logs/e7a_analyze.log`; the same values as E6a), while against greedy `kfac-W` the advantage is +23.5, +0.7, -0.2: on planted and global most of
E6a's gain was against a weak baseline.

## 9. Review round 1 (`verify/E7a_r1/REVIEW.md`): notes added by the orchestrator

The independent review found no blocking issue. It recomputed 750 numbers with 0 mismatches and reran 1,895 rows,
all identical. The wd = 0 training equals `e6c_kfac.train_record` bit for bit. Every pre-registered verdict
stands. The workflow does not repair non-blocking items, so the orchestrator records them here. Where they
correct the text above, this section takes precedence.

- **Wording of HA1.** "Did not shrink" (short answer, section 3) is too strong. On digits10, Spearman(Adv, R) is
  -0.28 and its seed bootstrap [-0.357, -0.175] excludes 0. That is a weak shrink, mostly from the weight-decay
  sweep. Better: *the advantage did not shrink consistently with R. It is weakly negative on digits10, near zero
  on planted, positive on global, and no task comes near -0.5.* The verdict word "contradicted" follows the
  SPEC's reading (one point per configuration, recipe counted once). It is fragile, though. If the recipe enters
  once per sweep (16 points), the values are -0.269 / -0.003 / +0.510, which reads "unclear". The robust
  statement is **HA1 not supported**.
- **Seed bootstrap provenance.** `e7a_analyze.py` was created after the last run row, and the sweep logs
  printed per-net R and Adv during the runs. So "written before the results were seen" cannot be verified.
  Treat the bootstrap as added after the runs: secondary, not pre-registered.
- **Deviation 1 (biases decayed too) changes effect sizes, not conclusions.** The reviewer reran with decay
  on weights only (90 nets). HA3 is unchanged: FAILS on all 3 tasks, and every global net still collapses at
  3e-2. HA1 is unchanged: -0.280 / +0.071 / +0.731. The planted and global Adv under decay shrink toward 0:
  - wd 1e-2: planted -7.1 -> -0.7, global -3.8 -> -0.6;
  - wd 1e-3: planted -3.6 -> -2.5, global -2.7 -> -1.2.

  Adv stays <= 0 in each case.
- **Output layer.** Part of the digits10 advantage comes from the 10 x 64 output layer. The reviewer kept that
  layer in full in both greedy arms, with the hidden layers sharing the rest of the same budget. Adv then
  moves:
  - from +23.5 to +17.7 at the recipe;
  - from +22.9 to +16.0 at 8 x steps;
  - from -42.5 to -27.8 at wd 3e-2.

  No mark changes.
- **"Huge weights" is imprecise.** Global at 8 x steps: R is 8 to 53 in 6 of 10 seeds, and the training loss
  is about ln 2 in every seed (constant output). The global nets at wd 3e-2 have weights that are numerically
  0 (|W|/|W0| <= 1e-43). They did not blow up.
- **Summary exclusion.** "digits10 at width <= 128 and wd <= 1e-3 (Adv +1.2 to +38.8)" should exclude lr 0.3,
  where every net is at chance and Adv is 0.
- **Section 4.2:** "with greedy allocation it does not [fall with R]" should read "does not reach -0.5". With
  greedy allocation, digits10 at rho 0.2 is -0.456 and planted at rho 0.05 is -0.346.
- **Headroom ("ceiling") hypothesis, refined (descriptive).** On digits10 and planted, Adv tracks the headroom
  of greedy kfac-W (Spearman +0.85, +0.80), but headroom is unrelated to R there (+0.04, +0.06). The seed arm's
  own compression loss does rise with R (+0.51, +0.26). So the ceiling explains the spread of Adv, not its
  relation to R.
- "Collapsed" was defined on full test accuracy. Defined on val, it gives the identical 47 nets.
- Relative-rank averages include the output layer, which is 1 x 64 on planted and global (relative rank
  always 1). Comparisons within a task are unaffected. Levels across tasks are not comparable.

**What E7a means after review:** keeping the seed pays when compressing W itself loses accuracy at the budget,
and it stops paying under weight decay. In the sweep it did not track how far W moved from W_0. Weight decay
is the strongest lever. On digits10, from wd 0 to wd 3e-2, the relative 90%-energy rank of W falls from
0.570 to 0.140, and that of Delta W rises from 0.279 to 0.572. Decay makes W itself low rank and Delta W
nearly full rank. R is 0.97 there, so |Delta W| is about |W_0|; that fits decay removing W_0 (an
inference, not measured directly). So compressing W directly wins (digits10 wd 3e-2:
kfac-W 0.952 against seed+kfac-dW 0.527).
