# RESULT E34: gradient usefulness vs layer compressibility (E3), and spending a budget by it (E4)

Date 2026-12-23. CPU only, 1 thread, `nice -n 15`, on a shared machine (load average 25-55 on 10 cores).
No internet was used. Everything below is from runs in this directory.

## 0. Bottom line

- **H3.1 FAILS**: no per-layer gradient score (gn, U = -lca, gsnr, taylor, fisher) predicts which layer
  is compressible better than depth / size / norm / activation-rank baselines (7 of 8 cells FAILS, 1
  fragile WORKS; pooled FAILS for both truths). On these 4 nets the gradient scores mostly re-discover
  layer depth and size.
- **H3.2 FAILS** (the owner's direction): layers whose updates lowered the loss most are usually the
  LEAST compressible (6 of 8 cells have positive rho(U, G); e.g. mlp_planted, rank: +0.823
  [+0.686, +0.931]). The one exception equals the layer-size ranking.
- **H4 FAILS as a general claim**: giving the compression budget to layers in proportion to usefulness
  beats a uniform split (pooled +0.9 to +4.2 points after fine-tuning), random splits (4 of 4 pooled
  settings) and the inverse split, "compress the useful layers more" (3 of 4 for U, 4 of 4 for taylor),
  but it does not beat plain global magnitude pruning
  (pooled -0.15 and -0.55 points) and beats the global singular-value threshold only on one net.
- The SPEC's usefulness measure (10-step val loss-change allocation) is itself coarse: on digits it is
  earned entirely in the first 10% of training; on the binary tasks the windowed integral does not add
  up to the real val loss change.
- Seeds: tuning 100-102, final 0-9 (E4 CNN: 0-5). Splits: E3 uses val only; E4 reports test.

## 1. Questions

- **E3 (owner's idea 2, core).** During backprop, record per-layer gradient scores. Do the layers whose
  updates "help most" tell us which layers can be compressed (low-rank or pruned) with little damage?
  - H3.1: some gradient score predicts per-layer compressibility better than the best cheap non-gradient
    statistic (depth, size, norm, ranks).
  - H3.2 (owner's direction): high-usefulness layers, or their neighbours, are the MORE compressible ones.
- **E4 (idea 2 applied).** Keep 25% or 10% of the hidden-layer weights. Does giving each layer a share
  of the budget proportional to its gradient usefulness beat a uniform split and the standard global
  magnitude / global singular-value threshold?

## 2. Symbols

- l = weight layer (0 = first). L = number of weight layers: 6 for the MLPs (5 hidden + readout), 4 for
  the CNN (3 conv + readout).
- g_l(t) = minibatch gradient of layer l's weights used at SGD step t. dtheta_l(t) = theta_l(t+1) - theta_l(t)
  (includes momentum).
- `gn` = mean over steps of |g_l|^2; `gn_pw` = gn / #weights of the layer.
- `lca_tr` = sum_t g_l(t) . dtheta_l(t). `lca_va` = sum over 10-step windows of
  gval_l(theta_t) . (theta_{t+10} - theta_t), gval = gradient of the full-val loss.
- **Usefulness U = -lca** (U_tr from lca_tr, U_va from lca_va). U > 0: the layer's moves lowered the loss.
- `gsnr` = in the last 30% of training (5 checkpoints), 8 minibatch gradients per checkpoint; per weight
  mean^2 / variance, averaged over the layer.
- `taylor` = sum |w * gval| at the end. `fisher` = sum over val examples of |per-example gradient|^2.
- Baselines: `idx` (layer index), `nparams`, `frob` = |W|_F, `srank` = |W|_F^2 / |W|_2^2,
  `erank` = exp(entropy of normalised singular values) of the layer's centred output activations on val
  (conv: one row per sample and pixel, one column per channel).
- **Truth G** (val split, one layer compressed at a time, all others intact): `G_rank` = mean val
  accuracy drop over rank fractions {0.05, 0.1, 0.25, 0.5} of the layer's full rank (rank = ceil(f * full
  rank)); `G_prune` = same over magnitude sparsities {50, 75, 90, 95}%. Conv kernels reshaped to
  (out, in*3*3). **Large G = hard to compress.** Accuracies are fractions in E3 and percentage points in E4.
- rho = Spearman correlation across the L layers of one net and one seed.
- CI = 95% percentile bootstrap over seeds of the mean (`common.paired_ci`, 10,000 resamples).

## 3. Setup

Nets (all SGD momentum 0.9, batch 64, constant lr; He-uniform init seeded like `common.MLP`):

| net | task | architecture | lr, steps (picked on val, tuning seeds 100-102) | val acc | test acc |
|---|---|---|---|---|---|
| mlp_digits10 | digits10 (10 classes) | MLP 64-[64]x5-10 | 0.03, 4000 | 0.9643 | 0.9628 |
| mlp_planted | planted (binary, 1 logit) | MLP 20-[64]x5-1 | 0.03, 4000 | 0.8834 | 0.8820 |
| mlp_global | global (binary, 1 logit) | MLP 20-[64]x5-1 | 0.1, 2000 | 0.8931 | 0.8873 |
| cnn_digits10 | digits10 as 1x8x8 | conv3x3 1-16, 16-32, 32-32 (pad 1, ReLU), linear 2048-10 | 0.01, 2000 | 0.9752 | 0.9756 |

Accuracies are means over final seeds 0-9. Grid: lr in {0.01, 0.03, 0.1} x steps in {2000, 4000}, mean
val accuracy over the 3 tuning seeds, ties to fewer steps then smaller lr (the CNN tied at 2000 and 4000
steps). lr 0.1 diverged or collapsed for mlp_digits10 (val 0.38) and mlp_planted (val 0.54).

E3 trains each net once per seed (13 seeds: 100-102 tuning, 0-9 final) with all scores tracked, then
computes truths and baselines. These 52 state_dicts are saved in `results/e3_nets/` (5.3 MB) and are the
nets E4 compresses.

### Exact commands (all from `research_ideas/partition_gradient/code`, each prefixed by
`OMP_NUM_THREADS=1 nice -n 15 /Users/<owner>/.venvs/orin/bin/python`)

```
e3_importance.py grid mlp_digits10 mlp_planted mlp_global        # log: logs/e3_grid_mlp.log
e3_importance.py grid cnn_digits10                               # log: logs/e3_grid_cnn.log
e3_importance.py score <net> tune ; e3_importance.py score <net> final   (for each of the 4 nets)
                                                                 # logs: logs/e3_score_mlp2.log, logs/e3_score_cnn.log
e3_importance.py analyze ../results/e3_importance_analysis.json  # -> logs/e3_analysis.md
e3_extra.py                                                      # -> logs/e3_extra.md (not pre-registered)
e3_lca_check.py                                                  # -> logs/e3_lca_check.log (not pre-registered)
e4_allocate.py ftlr mlp_digits10 mlp_planted mlp_global          # log: logs/e4_ftlr_mlp.log
e4_allocate.py run <mlp net> final                               # log: logs/e4_run_mlp.log
e4_cnn.py 0,1,2,3,4,5                                            # log: logs/e4_run_cnn.log
e4_allocate.py analyze ../results/e4_allocate_analysis.json      # -> logs/e4_analysis.md
```

All recorded processes exited with status 0 (checked: `EXIT ... 0` lines in the logs).

### Scripts and code identity (the `code` field the Recorder writes)

| script | results file | code identity |
|---|---|---|
| `code/e3_importance.py` (grid, choice) | `results/e3_importance.jsonl` | `3967277356e712e2` |
| `code/e3_importance.py` (score rows used in all analyses) | `results/e3_importance.jsonl` | `2f6cd0ad8a8b11b0` |
| `code/e4_allocate.py` (ftlr, MLP final runs) | `results/e4_allocate.jsonl` | `23c2868c2441f94c` |
| `code/e4_cnn.py` (CNN final runs, reuses `e4_allocate.run_one`) | `results/e4_allocate.jsonl` | `d97b2d2e887c2d1f` |
| `code/e3_extra.py` (extra diagnostics, read-only) | none (stdout) | n/a |
| `code/e3_lca_check.py` (window-size check, rows kind='lca_check') | `results/e3_importance.jsonl` | `d9363a872c20627e` |

`results/e3_importance.jsonl` also holds 13 older `mlp_digits10` score rows with code `3967277356e712e2`
from a run I stopped to add the "late" diagnostic (log `logs/e3_score_mlp.log`). The re-run reproduced
them exactly (val, test, G_rank, U_va identical for all 13 seeds); analyses use the last row per (net,
seed). The current `e3_importance.py` is the file that produced the score rows (identity still
`2f6cd0ad8a8b11b0`). Only the `analyze` function of `e4_allocate.py` was edited after its runs (to handle
the reduced CNN run); the current file's identity is `29bd8703321f242c`, and the run code path is
unchanged.

Runtime (wall clock, shared machine, at most 2 of my processes at once): E3 grid about 6 min (CNN) and
2 min (MLPs); E3 scoring about 2 min for the 39 MLP runs and 8 min for the 13 CNN runs; E4 lr selection
4 min; E4 MLP final runs about 8 min; E4 CNN final runs about 23 min (one CNN fine-tuning took about 4 s
under load). First run started 22:50, last run ended 23:29: about 40 min in total.

## 4. E3 results

### 4.1 What the layers look like (means over final seeds; full table in `logs/e3_extra.md`)

| net | U_va by layer | G_rank by layer | G_prune by layer |
|---|---|---|---|
| mlp_digits10 | 1.38, 1.79, 1.98, 2.09, 2.19, 2.77 | 0.151, 0.188, 0.156, 0.174, 0.157, 0.478 | 0.103, 0.095, 0.086, 0.070, 0.045, 0.108 |
| mlp_planted | 24.8, 11.1, 7.61, 6.57, 4.98, 3.59 | 0.251, 0.056, 0.040, 0.033, 0.014, 0.000 | 0.204, 0.077, 0.076, 0.066, 0.040, 0.074 |
| mlp_global | 4.86, 6.13, 2.87, 2.18, 2.13, 2.02 | 0.123, 0.011, 0.001, 0.004, 0.004, 0.000 | 0.108, 0.035, 0.012, 0.009, 0.001, 0.011 |
| cnn_digits10 | 0.044, 0.664, 1.35, 6.24 | 0.129, 0.108, 0.109, 0.525 | 0.121, 0.031, 0.027, 0.015 |

Observed facts:
- On the binary tasks the first layer (20 -> 64, the smallest layer) is by far the hardest to compress,
  and almost every score (U, gn, taylor, fisher, |W|_F) decreases with depth. So most scores rank layers
  the same way as the layer index does.
- The readout of the 10-class nets (10 x 64 or 10 x 2048) is the hardest to truncate in rank (rank 1-5 of
  10 destroys classes). The binary readout (1 x 64) has rank 1 and cannot be truncated (G_rank = 0).
- In the CNN, U grows with layer size (144, 4608, 9216, 20480 weights), so U_va orders layers exactly as
  `nparams` and `idx` do.

### 4.2 The measurement itself: lca_va is mostly an early-training quantity

The 10-step first-order integral does not add up to the actual change of the val loss (dL_val):

| net | dL_val (whole run) | relative error of the summed windowed integral (trapezoid, incl. biases) | dL_val after the first 10% | summed integral after 10% | its absolute error | share of sum U_va earned in the first 10% of steps |
|---|---|---|---|---|---|---|
| mlp_digits10 | -2.561 | 0.52 | +0.058 | +0.058 | 0.000 | 1.00 |
| mlp_planted | -1.108 | 4.99 | -0.012 | -1.415 | 1.438 | 0.32 |
| mlp_global | -0.505 | 2.28 | -0.017 | -0.725 | 0.720 | 0.15 |
| cnn_digits10 | -2.812 | 0.40 | +0.017 | +0.017 | 0.000 | 1.00 |

(medians over final seeds 0-9.)
On digits, the val loss RISES after the first 10% of training (overfitting): every layer's later moves
have U close to 0 or negative, and all of U_va is earned in the first 400 (MLP) / 200 (CNN) steps,
where the 10-step windows are too coarse (error about 50%). On digits the late windows are exact (the
check passes to 3 decimals, which also validates the bookkeeping code). On planted / global the windowed
integral is wrong throughout: after 10% of training it claims the moves lowered the val loss by 1.4
(planted) while the val loss barely moved (-0.012).

Check that this is dynamics, not a bookkeeping bug (`code/e3_lca_check.py`, tuning seed 100, steps
400-600, trapezoid rule, val split):

| net | actual dL_val | 10-step windows | 1-step windows |
|---|---|---|---|
| mlp_planted | -0.0731 | -0.1180 | -0.0962 |
| mlp_global | -0.0465 | -0.1850 | -0.0512 |
| mlp_digits10 | +0.0155 | +0.0155 | +0.0155 |

Shrinking the window moves the integral toward the true change (almost closes the gap on global; on
planted even single steps leave a 30% error). So on the binary tasks the steps are large relative to how
far the val loss is from locally quadratic (effective step lr / (1 - momentum) = 0.3 to 1.0); the code
is exact where the steps are small. Interpretation: the SPEC's U_va is a coarse,
mostly early-training signal. I added `U_va_late` (windows after 10% only) and `U_va_trap` (trapezoid
rule) as diagnostics; they are never used to pick the primary score.

### 4.3 H3.1: does a gradient score predict G better than the best non-gradient baseline?

Procedure (fixed before looking at final seeds): on the 3 tuning seeds, compute every score's mean rho
with G; its sign fixes the score's orientation; the best baseline and the best gradient score (pool: gn,
gn_pw, U_tr, U_va, gsnr, taylor, fisher; ties go to the first in this order) are those with the largest
|mean rho|. On final seeds 0-9: difference of oriented rho, primary gradient score minus best baseline.
Marks: WORKS if mean >= 0.2 and CI lower > 0; FAILS if CI upper < 0.2.

| truth | net | best baseline (tuning rho) | primary gradient score (tuning rho) | difference, final seeds [95% CI] | verdict |
|---|---|---|---|---|---|
| G_rank | mlp_digits10 | nparams (-0.655) | taylor (-0.714) | -0.329 [-0.483, -0.163] | FAILS |
| G_rank | mlp_planted | idx (-0.886) | U_tr (+0.886) | -0.029 [-0.057, -0.006] | FAILS |
| G_rank | mlp_global | idx (-0.600) | fisher (+0.600) | +0.000 [+0.000, +0.000] | FAILS |
| G_rank | cnn_digits10 | erank (-0.800) | gn_pw (+0.733) | -0.160 [-0.300, -0.020] | FAILS |
| G_rank | pooled (per-seed mean over the 4 nets) | | | -0.129 [-0.198, -0.062] | FAILS |
| G_prune | mlp_digits10 | srank (-0.707) | gn_pw (+0.526) | +0.458 [+0.183, +0.693] | WORKS |
| G_prune | mlp_planted | erank (+0.505) | U_tr (+0.524) | +0.057 [-0.029, +0.154] | FAILS |
| G_prune | mlp_global | idx (-0.905) | fisher (+0.905) | +0.000 [+0.000, +0.000] | FAILS |
| G_prune | cnn_digits10 | idx (-0.611) | gn (-0.611) | +0.000 [+0.000, +0.000] | FAILS |
| G_prune | pooled | | | +0.129 [+0.052, +0.198] | FAILS |

A difference of exactly 0 with a zero-width CI means the two scores ranked the layers identically in every
final seed (both are monotone in depth or size).

The single WORKS (mlp_digits10, G_prune) is fragile: the tuning-picked baseline (srank, tuning rho
-0.707) collapsed on the final seeds (raw rho -0.112). Against `nparams`, the best baseline in hindsight
on final seeds, gn_pw leads by +0.150 [-0.099, +0.347] (post-hoc, not a pre-registered test). Raw final
rho of gn_pw with G_prune: +0.570 [+0.370, +0.745].

Secondary truths (val LOSS increase instead of accuracy drop, same procedure): G_rank_loss: FAILS on 3
nets, UNCLEAR on the CNN (+0.020 [-0.300, +0.340]); G_prune_loss: FAILS on 3 nets, UNCLEAR on mlp_digits10
(+0.331 [-0.034, +0.663]). Pooled: -0.055 [-0.136, +0.022] and +0.086 [-0.016, +0.176], both FAILS.
Per-score tables for every net and truth: `logs/e3_analysis.md`.

**Power.** rho is computed over only L = 6 layers (MLP) or 4 (CNN); neighbour correlations use 5 or 3
pairs. From memory (unverified): for n = 6 a single Spearman needs |rho| >= 0.886 for two-sided p < 0.05,
and for n = 4 no value reaches it. The 10 seeds make the mean rho precise, but the seeds repeat the SAME
layer structure, so the CIs measure seed-to-seed reproducibility on these 4 architectures, not a claim
about layers in general. The effective sample for "does usefulness track compressibility across layers"
is 4 architectures with 4-6 layers each.

**Verdict H3.1: FAILS** on 7 of 8 pre-registered (net, truth) cells and on both pooled tests; one WORKS
that does not survive a post-hoc check against a different baseline. Gradient scores mostly re-discover
depth / layer size.

### 4.4 H3.2: are high-usefulness layers (or their neighbours) the MORE compressible ones?

Owner's direction = NEGATIVE rho(U, G). Rule I applied (the SPEC gives no marks here): "owner-dir"
(= WORKS) if the CI is entirely below 0, "opposite" (= FAILS) if entirely above 0, else "unclear"
(= UNCLEAR). U = U_va (SPEC primary).

| truth | net | self rho(U_l, G_l) | next rho(U_l, G_l+1) | previous rho(U_l, G_l-1) |
|---|---|---|---|---|
| G_rank | mlp_digits10 | +0.217 [+0.034, +0.394] opposite | +0.060 [-0.260, +0.370] unclear | +0.270 [-0.030, +0.550] unclear |
| G_rank | mlp_planted | +0.823 [+0.686, +0.931] opposite | +0.780 [+0.650, +0.890] opposite | +0.790 [+0.640, +0.920] opposite |
| G_rank | mlp_global | +0.547 [+0.421, +0.678] opposite | +0.151 [-0.070, +0.380] unclear | +0.730 [+0.600, +0.840] opposite |
| G_rank | cnn_digits10 | +0.580 [+0.400, +0.780] opposite | +0.800 [+0.650, +0.950] opposite | -0.050 [-0.500, +0.450] unclear |
| G_prune | mlp_digits10 | -0.059 [-0.327, +0.219] unclear | -0.189 [-0.439, +0.071] unclear | -0.325 [-0.610, -0.040] owner-dir |
| G_prune | mlp_planted | +0.606 [+0.417, +0.794] opposite | +0.320 [+0.020, +0.620] opposite | +0.720 [+0.570, +0.860] opposite |
| G_prune | mlp_global | +0.709 [+0.583, +0.811] opposite | +0.610 [+0.370, +0.790] opposite | +0.840 [+0.770, +0.910] opposite |
| G_prune | cnn_digits10 | -0.780 [-0.900, -0.640] owner-dir | -0.500 [-0.800, -0.150] owner-dir | -0.750 [-0.900, -0.600] owner-dir |

Counts: layer itself, 6 of 8 cells opposite, 1 owner-dir, 1 unclear. Neighbours: 8 of 16 opposite,
3 owner-dir, 5 unclear. U_tr gives the same picture (`logs/e3_analysis.md`).

The only owner-direction cell for the layer itself (CNN, G_prune) is exactly the `idx` / `nparams`
ranking (raw rho -0.780 for all three): the big late layers have large U because they have many weights,
and big layers are easy to prune. It says nothing beyond "big layers prune well".

Depth-free check (not pre-registered, `code/e3_extra.py`): within each layer, z-score U and G across the
10 final seeds and correlate over all (layer, seed) pairs. This asks: in a seed where layer l was more
useful than usual, is layer l more or less compressible than usual? For U_va: mlp_digits10 +0.059
[-0.372, +0.521] (G_rank) and -0.003 [-0.330, +0.291] (G_prune); mlp_planted +0.173 [-0.339, +0.535],
+0.202 [-0.196, +0.445]; mlp_global +0.148 [-0.265, +0.482], -0.120 [-0.427, +0.173]; cnn_digits10
-0.321 [-0.485, -0.071] (owner direction), -0.289 [-0.498, +0.073]. So, once depth is removed, U carries
little information about compressibility, except a weak owner-direction link for rank truncation in the
CNN (also seen for U_tr, -0.429 [-0.577, -0.274], and gn, -0.430 [-0.643, -0.207]), and a weak
opposite link for U_tr / gn on planted (+0.32 to +0.44, CIs above 0).

**Verdict H3.2: FAILS** (the owner's direction is not supported: for the layer itself, 6 of 8 cells
have the opposite sign, as the SPEC's prior expected; the 1 owner-direction cell is the layer-size
ranking). Neighbours: mixed,
mostly opposite. Interpretation: a layer whose updates reduce the loss a lot is usually a layer the
network depends on, so compressing it hurts.

## 5. E4 results

### 5.1 Setup

- Budget B = frac x (number of hidden weights), frac in {0.25, 0.10}. "Hidden weights" = weights of every
  layer except the readout (MLP: 5 Linear layers; CNN: 3 conv layers). Biases and the readout are never
  compressed. Low-rank: rank r of an m x n layer costs r(m + n), used only where it saves parameters, else
  the layer stays dense. Pruning: keep the k largest |w| of the layer. Every layer keeps at least the cost
  of rank 1 (m + n weights), so no layer is switched off.
- Arms: `uniform` (same kept fraction in every layer); `global` (prune: one magnitude threshold over all
  hidden weights; rank: one threshold on sigma_i / sigma_1 over all layers); `prop_U` (budget share
  proportional to U_va from E3); `prop_taylor` (proportional to taylor); `inv_U`, `inv_taylor`
  (proportional to 1 / score; `inv_U` is the owner's H3.2 direction: compress the useful layers MORE);
  `random` (Dirichlet(1) shares; 10 draws for the MLPs, 3 for the CNN; per-seed mean); `greedy` (reference
  only: from the floor, repeatedly give one more rank, or 1/20 of the free budget of weights, to the layer
  with the largest val-loss decrease per added parameter, no fine-tuning).
- Fine-tuning (FT): 300 steps SGD momentum 0.9, batch 64, train split, the same minibatch stream for
  every arm; masks and factor ranks fixed (factors A, B are trained). One FT lr per net, chosen on the
  tuning seeds 100-102 by mean val accuracy after FT over all non-oracle arms, from {lr, lr/3, lr/10}:
  mlp_digits10 0.01 (lr/3), mlp_planted 0.03 (lr), mlp_global 0.0333 (lr/3). CNN: 0.01 = its training
  lr, NOT tuned (time budget). No FT run diverged (0 of 2280 final rows).
- Seeds: final 0-9 for the MLPs, 0-5 for the CNN (time budget). Pooled = per-seed mean over the 4 nets
  on the common seeds 0-5. Test accuracy read once per (arm, seed) without FT and once after FT.
- Budget actually used (kept / B, mean): 0.97-0.99 for the rank arms (integer ranks), 0.99-1.00 for
  pruning. All arms are within the same budget.
- H4 marks per cell, against each baseline: WORKS if mean >= +0.5 points and CI lower > 0; FAILS if CI
  upper < +0.5. H4 (beat BOTH) for a cell: WORKS if WORKS against both, FAILS if FAILS against either,
  else UNCLEAR (my combination rule).

### 5.2 Main table: test accuracy after 300 fine-tuning steps (percentage points, mean over seeds)

Uncompressed test accuracy: mlp_digits10 96.28, mlp_planted 88.20, mlp_global 88.73, cnn_digits10 97.96
(CNN seeds 0-5).

| method, keep | net | uniform | global | prop_U | prop_taylor | inv_U | inv_taylor | random | greedy |
|---|---|---|---|---|---|---|---|---|---|
| rank 25% | mlp_digits10 | 93.69 | 93.00 | 90.33 | 93.06 | 93.67 | 91.50 | 68.53 | 72.78 |
| rank 25% | mlp_planted | 80.21 | 80.73 | 88.49 | 88.59 | 78.84 | 75.25 | 81.50 | 78.49 |
| rank 25% | mlp_global | 82.16 | 90.99 | 89.89 | 90.28 | 91.13 | 85.78 | 86.77 | 76.83 |
| rank 25% | cnn_digits10 | 97.36 | 97.59 | 97.45 | 97.92 | 97.73 | 97.64 | 97.81 | 97.69 |
| rank 10% | mlp_digits10 | 76.44 | 72.31 | 69.78 | 81.61 | 76.58 | 69.17 | 46.88 | 51.72 |
| rank 10% | mlp_planted | 72.62 | 73.75 | 85.42 | 79.49 | 65.09 | 66.12 | 72.79 | 74.15 |
| rank 10% | mlp_global | 75.63 | 91.38 | 91.03 | 90.07 | 80.62 | 67.99 | 79.75 | 70.54 |
| rank 10% | cnn_digits10 | 97.13 | 96.81 | 96.99 | 96.67 | 97.04 | 97.04 | 97.13 | 96.81 |
| prune 25% | mlp_digits10 | 95.17 | 95.19 | 95.14 | 95.61 | 95.53 | 94.69 | 94.50 | 95.58 |
| prune 25% | mlp_planted | 88.91 | 89.60 | 89.74 | 89.71 | 86.71 | 86.08 | 87.93 | 89.74 |
| prune 25% | mlp_global | 87.27 | 90.19 | 90.31 | 90.35 | 89.24 | 85.48 | 87.49 | 90.49 |
| prune 25% | cnn_digits10 | 97.92 | 97.87 | 97.92 | 97.87 | 97.96 | 97.82 | 97.84 | 97.82 |
| prune 10% | mlp_digits10 | 92.78 | 92.69 | 92.89 | 93.47 | 93.14 | 92.36 | 91.56 | 93.25 |
| prune 10% | mlp_planted | 82.43 | 89.11 | 88.66 | 88.98 | 79.82 | 78.33 | 83.28 | 84.98 |
| prune 10% | mlp_global | 78.55 | 89.45 | 88.51 | 89.58 | 81.76 | 74.81 | 82.22 | 88.82 |
| prune 10% | cnn_digits10 | 97.41 | 98.10 | 97.36 | 97.78 | 97.96 | 97.82 | 97.79 | 97.78 |

(The compressed binary-task nets can exceed the uncompressed ones: those nets overfit, and compressing
plus 300 FT steps acts as regularisation.)

### 5.3 H4 after fine-tuning: paired differences (points, mean [95% CI], verdict per baseline)

| method, keep | comparison | mlp_digits10 | mlp_planted | mlp_global | cnn_digits10 | pooled |
|---|---|---|---|---|---|---|
| rank 25% | prop_U - uniform | -3.36 [-8.00, -0.42] FAILS | +8.29 [+6.26, +10.28] WORKS | +7.73 [+7.17, +8.32] WORKS | +0.09 [-0.14, +0.42] FAILS | +2.77 [+0.99, +4.28] WORKS |
| rank 25% | prop_U - global | -2.67 [-7.19, +0.31] FAILS | +7.76 [+5.20, +10.41] WORKS | -1.10 [-1.82, -0.30] FAILS | -0.14 [-0.74, +0.56] UNCLEAR | +0.37 [-2.00, +2.30] UNCLEAR |
| rank 25% | prop_taylor - uniform | -0.64 [-1.31, +0.06] FAILS | +8.38 [+6.60, +10.09] WORKS | +8.12 [+7.66, +8.60] WORKS | +0.56 [+0.19, +0.88] WORKS | +4.33 [+3.45, +5.04] WORKS |
| rank 25% | prop_taylor - global | +0.06 [-0.69, +0.86] UNCLEAR | +7.86 [+5.55, +10.48] WORKS | -0.70 [-1.37, +0.09] FAILS | +0.32 [-0.05, +0.79] UNCLEAR | +1.93 [+0.93, +3.18] WORKS |
| rank 10% | prop_U - uniform | -6.67 [-15.47, +0.47] FAILS | +12.80 [+10.27, +15.26] WORKS | +15.39 [+14.58, +16.14] WORKS | -0.14 [-0.32, +0.00] FAILS | +3.94 [+1.15, +6.56] WORKS |
| rank 10% | prop_U - global | -2.53 [-10.97, +5.14] UNCLEAR | +11.67 [+8.22, +14.71] WORKS | -0.35 [-0.87, +0.17] FAILS | +0.19 [-0.23, +0.79] UNCLEAR | +1.01 [-1.57, +3.69] UNCLEAR |
| rank 10% | prop_taylor - uniform | +5.17 [+1.97, +8.25] WORKS | +6.87 [+0.15, +11.97] WORKS | +14.43 [+13.85, +15.11] WORKS | -0.46 [-0.88, -0.09] FAILS | +6.21 [+3.67, +8.07] WORKS |
| rank 10% | prop_taylor - global | +9.31 [+4.25, +14.39] WORKS | +5.74 [-1.81, +12.02] UNCLEAR | -1.31 [-2.04, -0.59] FAILS | -0.14 [-0.74, +0.65] UNCLEAR | +3.29 [-0.94, +6.23] UNCLEAR |
| prune 25% | prop_U - uniform | -0.03 [-0.67, +0.56] UNCLEAR | +0.83 [+0.52, +1.14] WORKS | +3.04 [+2.67, +3.42] WORKS | -0.00 [-0.46, +0.46] FAILS | +0.89 [+0.72, +1.06] WORKS |
| prune 25% | prop_U - global | -0.06 [-0.69, +0.53] UNCLEAR | +0.14 [-0.38, +0.83] UNCLEAR | +0.12 [-0.05, +0.29] FAILS | +0.05 [-0.46, +0.46] FAILS | -0.15 [-0.37, +0.07] FAILS |
| prune 25% | prop_taylor - uniform | +0.44 [+0.03, +0.92] UNCLEAR | +0.79 [+0.47, +1.11] WORKS | +3.09 [+2.71, +3.52] WORKS | -0.05 [-0.51, +0.46] FAILS | +1.12 [+0.84, +1.39] WORKS |
| prune 25% | prop_taylor - global | +0.42 [-0.08, +0.94] UNCLEAR | +0.11 [-0.46, +0.82] UNCLEAR | +0.17 [+0.01, +0.31] FAILS | +0.00 [-0.14, +0.14] FAILS | +0.08 [-0.06, +0.21] FAILS |
| prune 10% | prop_U - uniform | +0.11 [-0.28, +0.58] UNCLEAR | +6.23 [+5.34, +7.16] WORKS | +9.96 [+9.18, +10.81] WORKS | -0.05 [-0.28, +0.19] FAILS | +4.15 [+3.73, +4.60] WORKS |
| prune 10% | prop_U - global | +0.19 [-0.28, +0.69] UNCLEAR | -0.45 [-1.33, +0.28] FAILS | -0.94 [-1.34, -0.60] FAILS | -0.74 [-1.20, -0.32] FAILS | -0.55 [-0.86, -0.20] FAILS |
| prune 10% | prop_taylor - uniform | +0.69 [-0.11, +1.42] UNCLEAR | +6.54 [+5.54, +7.45] WORKS | +11.04 [+10.30, +11.84] WORKS | +0.37 [-0.28, +1.02] UNCLEAR | +4.75 [+4.30, +5.30] WORKS |
| prune 10% | prop_taylor - global | +0.78 [+0.31, +1.22] WORKS | -0.14 [-0.79, +0.35] FAILS | +0.13 [+0.00, +0.25] FAILS | -0.32 [-0.74, +0.05] FAILS | +0.04 [-0.33, +0.33] FAILS |

Counts over the 16 (net, method, budget) cells after FT:
- prop_U: beats uniform (WORKS) in 8 of 16, beats global in 2 of 16, FAILS against global in 8 of 16.
  Beats both (H4 WORKS) in 2 of 16: mlp_planted, rank 25% and rank 10%. H4 FAILS in 11, UNCLEAR in 3.
  Pooled: WORKS against uniform at all 4 (method, budget) settings; against global UNCLEAR for rank and
  FAILS for pruning (-0.15 [-0.37, +0.07] at 25%, -0.55 [-0.86, -0.20] at 10%).
- prop_taylor: beats uniform in 10 of 16, global in 3 of 16, FAILS against global in 7 of 16. H4 WORKS
  in 2 of 16 (mlp_planted rank 25%, mlp_digits10 rank 10%), FAILS in 9, UNCLEAR in 5. Pooled H4 WORKS
  only for rank 25% (+4.33 vs uniform, +1.93 [+0.93, +3.18] vs global).

### 5.4 H4 without fine-tuning (full tables in `logs/e4_analysis.md`)

Without FT these budgets mostly destroy the nets: rank 10% leaves mlp_digits10 at 9.7-11.6% (chance is
10%) and mlp_planted at 51-54% (chance 50%) for every arm, so many no-FT differences are floor effects.
Counts over 16 cells: prop_U H4 WORKS 0 of 16 (FAILS 11, UNCLEAR 5); prop_taylor H4 WORKS 2 of 16
(cnn rank 25%, mlp_digits10 prune 10%). Pooled (seeds 0-5):

| method, keep | prop_U - uniform | prop_U - global | prop_taylor - uniform | prop_taylor - global |
|---|---|---|---|---|
| rank 25% | +5.28 [+4.10, +6.51] WORKS | +6.48 [+2.38, +10.58] WORKS | +4.09 [+1.77, +6.07] WORKS | +5.28 [+0.51, +8.68] WORKS |
| rank 10% | -1.99 [-4.82, +0.35] FAILS | +0.94 [-4.76, +6.22] UNCLEAR | -6.21 [-9.49, -4.00] FAILS | -3.28 [-7.41, +2.58] UNCLEAR |
| prune 25% | +0.74 [-0.64, +2.09] UNCLEAR | -3.75 [-5.20, -2.24] FAILS | +4.00 [+1.59, +6.39] WORKS | -0.49 [-3.55, +2.05] UNCLEAR |
| prune 10% | +1.36 [-0.38, +3.88] UNCLEAR | -3.51 [-5.51, -1.84] FAILS | +7.52 [+4.72, +11.07] WORKS | +2.66 [+1.01, +4.46] WORKS |

The pooled rank-25% WORKS against `global` is driven by the CNN, where the global singular-value
threshold leaves conv1 (16 x 9) at rank 1 and loses about 21 points before FT; after FT that gap is gone.

### 5.5 Controls: direction and the "oracle" (after FT, pooled over nets, seeds 0-5)

| comparison | rank 25% | rank 10% | prune 25% | prune 10% |
|---|---|---|---|---|
| prop_U - random | +7.13 [+5.02, +8.60] | +10.47 [+7.34, +13.58] | +1.37 [+0.93, +1.82] | +3.40 [+3.01, +3.77] |
| prop_taylor - random | +8.69 [+7.83, +9.71] | +12.74 [+10.65, +14.55] | +1.60 [+1.23, +1.99] | +4.00 [+3.35, +4.64] |
| prop_U - inv_U (owner's direction = inv_U) | +0.86 [-1.80, +2.68] | +3.76 [+2.73, +4.75] | +0.86 [+0.37, +1.34] | +4.11 [+3.18, +5.05] |
| prop_taylor - inv_taylor | +4.31 [+2.03, +6.50] | +10.77 [+8.51, +12.95] | +2.32 [+1.74, +2.89] | +6.57 [+5.86, +7.27] |
| global - uniform | +2.40 [+1.44, +3.31] | +2.92 [+1.19, +4.85] | +1.04 [+0.84, +1.29] | +4.71 [+4.33, +5.15] |
| greedy - uniform | -8.34 [-11.93, -4.79] | -6.58 [-10.16, -3.22] | +1.18 [+0.86, +1.52] | +3.36 [+2.76, +4.00] |
| greedy - global | -10.75 [-14.60, -7.03] | -9.50 [-13.74, -4.89] | +0.14 [-0.10, +0.33] | -1.35 [-1.97, -0.70] |

Observed facts:
- Giving MORE budget to high-usefulness layers beats giving them LESS (prop minus inv is positive in all
  8 pooled cells, CI above 0 in 7). This is the E4 form of H3.2, and it again goes against the owner's
  direction: useful layers should be compressed LESS.
- The whole gain over uniform comes from the binary-task MLPs, whose first layer (20 x 64, the smallest
  layer) carries most of U and is the least compressible (E3). Across the 10 final seeds, uniform keeps
  10-25% of it; prop_U and prop_taylor keep 30-100% of it (allocation examples at the end of
  `logs/e4_analysis.md`).
- Global magnitude pruning already does the same thing without any gradient information: with He init
  the 20-input layer's weights are larger (bound sqrt(6/20) vs sqrt(6/64)), so a single magnitude
  threshold keeps 47-65% of it. After FT, prop_U never beats global magnitude pruning by 0.5 points, and
  loses to it pooled at 10% (-0.55 [-0.86, -0.20]).
- For low-rank on mlp_planted, the global singular-value threshold keeps only 7-26% of the first layer
  (prop_U 46-100%), and prop_U wins by 7.8 and 11.7 points. On mlp_global the global threshold keeps 26%
  of it and is about 1 point better than prop_U; I have no clean explanation for the difference between
  the two tasks.
- On mlp_digits10 (all layers 64 x 64, U nearly flat and largest in the LAST layers) prop_U hurts rank
  compression (-3.4 and -6.7 points vs uniform).
- The CNN is insensitive: after FT every arm is within 1.3 points of the uncompressed net.
- The greedy "oracle" is not an upper bound: greedy on no-FT val loss is a poor proxy for accuracy after
  FT (for rank compression it loses 6.6-8.3 points to uniform and 9.5-10.8 to global, pooled).

**Verdict H4: FAILS as a general claim.** Usefulness-proportional allocation reliably beats a uniform
split (pooled WORKS at all four settings after FT), but it does not beat the standard global-magnitude
baseline for pruning (FAILS pooled at both budgets), and it beats the global singular-value threshold
only on one net (mlp_planted, rank: WORKS at both budgets). Overall H4 WORKS in 2 of 16 cells for prop_U
and 2 of 16 for prop_taylor after FT; 0 and 2 of 16 without FT.

## 6. Verdicts (by the SPEC marks)

| hypothesis | verdict | numbers |
|---|---|---|
| H3.1 gradient score predicts compressibility better than the best non-gradient baseline | FAILS (7 of 8 cells, both pooled tests); 1 fragile WORKS | pooled G_rank -0.129 [-0.198, -0.062]; pooled G_prune +0.129 [+0.052, +0.198]; only WORKS mlp_digits10 G_prune +0.458 [+0.183, +0.693] (vs nparams post hoc +0.150 [-0.099, +0.347]) |
| H3.2 high-usefulness layers (or neighbours) are MORE compressible | FAILS (opposite sign) | self: 6 of 8 cells opposite, e.g. mlp_planted G_rank +0.823 [+0.686, +0.931]; 1 owner-direction cell (CNN G_prune -0.780) equals the layer-size ranking; neighbours 8 opposite, 3 owner-direction, 5 unclear of 16 |
| H4 usefulness-proportional budget beats uniform AND global | FAILS overall (WORKS only on mlp_planted rank) | after FT pooled prop_U - uniform +0.89 to +4.15 (WORKS); prop_U - global magnitude -0.15 [-0.37, +0.07] (25%), -0.55 [-0.86, -0.20] (10%) FAILS; mlp_planted rank prop_U - global +7.76 / +11.67 WORKS |

## 7. Deviations from the SPEC and the task text (with reasons)

1. CNN in E4: 6 final seeds (0-5) instead of 10, 3 random allocations instead of 10, FT lr = training lr
   (0.01) without tuning. Reason: one CNN fine-tuning took about 4 s on the loaded machine; the full
   design would have taken about 45 min. Implemented in `code/e4_cnn.py`, which calls the same
   `e4_allocate.run_one`.
2. FT lr: the SPEC says only "same for all". I picked one per net on the tuning seeds from {lr, lr/3,
   lr/10} by mean val accuracy over all non-oracle arms (a first look on 2 nets showed lr = 0.03 can wreck
   fine-tuned low-rank factors).
3. "Hidden weight parameters" = all weight layers except the readout; readout and biases never
   compressed. Every layer keeps at least rank-1 cost (m + n). The SPEC does not define these.
4. "Proportional to U" = budget share proportional to the score, water-filled between the floor (m + n)
   and the layer size; U clipped below at 1e-3 x max U (U_va was positive in every hidden layer of every
   final net, smallest 0.018, so the clip did not bind). Rank arms: integer ranks floor(b / (m + n)), then the lost budget is
   handed back one rank at a time to the layers with the largest remainder that still fit (even when the
   remainder is negative; this is why `uniform` keeps 87% of CNN conv1 at the 25% rank budget).
5. Global singular-value threshold: sigma_i normalised by the layer's largest sigma_1.
6. Greedy oracle: criterion = no-FT val LOSS decrease per added parameter (smoother than accuracy). It
   turned out not to be an upper bound.
7. E3 `lca_va` uses the full val set every 10 steps (the task text; the SPEC said "val-batch").
8. Scores are oriented by the sign of their mean rho on the tuning seeds, and the primary gradient score
   is the one with the largest tuning |rho| (ties: first in SPEC order). The SPEC does not say how to
   handle a score that predicts G with a negative sign; without orientation every "inverse" predictor
   would count as bad.
9. H3.2 has no marks in the SPEC; my rule: owner-dir if CI < 0, opposite if CI > 0, else unclear.
10. Added diagnostics, never used for picking: U_va_late, U_va_trap, U_va_trap_late, with-bias versions,
    loss-based truths (G_rank_loss, G_prune_loss), and the depth-free test in `code/e3_extra.py`.
11. `fisher` = sum of squared per-example gradients over the whole val set (torch.func.vmap), not
    32 minibatches.
12. CNN effective rank: rows = (sample, pixel), columns = channels.
13. Base-net test accuracy of mlp_digits10 was read twice (a stopped run and its exact re-run; identical
    values). It is only descriptive and was not used for any choice.
14. CNN steps: 2000 and 4000 tied on val (identical mean 0.98143); tie broken to 2000 by the pre-set rule.

No bug found in `common.py`. `common.spearman` returns NaN for a constant vector; my analysis counts
those as rho = 0 and reports the count (there were none in the final seeds).

## 8. Surprises

- The SPEC's U_va is not a faithful loss-change allocation: on the binary tasks the 10-step windowed
  integral has a relative error of 2.3-5.0 over the whole run, and on digits all of U_va is earned in the first
  10% of training, after which the val loss rises (so later "usefulness" is about 0 or negative).
- Almost every gradient score is just a proxy for depth or layer size on these nets. When a gradient
  score predicts compressibility well, `idx`, `nparams`, `|W|_F` or `erank` predicts it about as well
  (identically, with a zero-width CI, in 3 of the 8 H3.1 cells).
- Global magnitude pruning already protects the small, important first layer, because He init gives it
  larger weights. That is why it is hard to beat.
- The greedy val-loss "oracle" lost to uniform by 6.6-8.3 points (pooled) for rank compression after FT.
- The overfit binary-task nets often get BETTER test accuracy after compression + 300 FT steps
  (e.g. mlp_global 88.7 -> 91.4 at rank 10% with global threshold).

## 9. What I would test next

1. A fine-tuning-aware truth: G measured after a short FT of the compressed layer. E3's G has no FT,
   and E4 shows FT changes the ranking of allocations a lot (no-FT accuracies near chance at 10%).
2. Remove the depth / size confound: rank units WITHIN a layer (neurons, channels) by usefulness and
   prune structurally; thousands of units give real statistical power, unlike 4-6 layers.
3. A faithful U: per-step (window 1) trapezoid LCA, or a higher-order integrator, on a few seeds, to see
   whether a correct U changes H3.1 / H4.
4. Equalise per-layer weight scales (e.g. re-parametrise each layer to unit RMS) and redo E4: does
   usefulness still match global magnitude when magnitude no longer encodes "first layer"?
5. Deeper nets (12+ layers, residual) where layer roles differ more than depth alone.

## Independent review, round 1 (note added by the lead; the text above is unchanged)
Reviewer's structured verdict: `verify/E34_r1/REVIEW_round1.json`; checks in `verify/E34_r1/`.
Reproduction: E3 bit for bit (4 nets x seeds 3, 7), E4 448 arm rows identical; own implementations of
lca_tr, gn, lca_va agree to 6e-8; H3.1, H3.2, H4 recomputed from the JSONL. **No blocking issue; every
per-cell verdict follows the marks.** Roll-up and robustness corrections:
- **H4 must be split by method.** Pruning: FAILS against global magnitude for both usefulness arms
  (pooled). Low rank: prop_U vs global is UNCLEAR pooled; prop_taylor is H4 **WORKS** pooled at rank 25%
  (+4.33 vs uniform, +1.93 [+0.93, +3.18] vs global).
- **H3.1 pooled G_prune FAILS is borderline**: CI upper +0.198 against the 0.2 mark (1 of 50 bootstrap
  seeds gives UNCLEAR), and it turns UNCLEAR without the readout layer. The binary nets' 1 x 64 readout has
  G_rank = 0 by construction (rank 1 cannot be truncated), a truth-measure artefact that favours
  depth-monotone scores. The pre-registered cells stand (7 FAILS, 1 WORKS).
- **H3.2 interpretation must be hedged**: once depth is removed, U is mostly uninformative, so the
  across-layer sign is largely depth or layer size, not evidence that useful layers are "depended on".
- CNN budgets: the global singular-value arm used 0.90-0.97 of its budget (others 0.98-0.99), which can
  only hurt the global baseline; no FAILS is at risk.
- Scores and truth share the val set (as the SPEC prescribes); this would favour gradient scores, so it
  cannot explain a FAILS.
