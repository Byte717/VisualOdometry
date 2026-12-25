# RESULT E5: using gradient "usefulness" while training (v2, repaired after review E5_r1)

Written 2026-12-23. CPU only, 1 thread, `nice -n 15`. No internet. Prior work below is from memory and unverified.
This is the repaired second version. Section 13 lists every review issue and what changed. The first
version's text is kept at the end (section 14), and its records are in `results/*_superseded_v1.jsonl`.

## 1. Question

The owner's idea 2: during backprop, record each layer's gradient. Find the layers whose updates help
most. Use that to "teach the model better", or to shrink the model at no loss.

E5 asks this in a small-data regime, where overfitting exists. It has three pre-registered uses (SPEC section E5):

- **E5a.** Gate or scale each layer's learning rate by how well its train gradient agrees with a held-out "guide" gradient.
- **E5b.** Every 300 steps, move 4 neurons from the least useful hidden layer to the most useful one.
- **E5c.** Freeze a layer once its usefulness falls below 10% of its peak. This saves backward compute.

**H5** (SPEC): an arm WORKS if it gains at least 0.5 points over its matching baseline (mean >= +0.5 and
95% CI lower bound > 0). It FAILS if the CI upper bound is < +0.5. Otherwise it is UNCLEAR. E5c also has a
compute mark: it WORKS if the arm saves >= 20% of backward compute and the CI lower bound of its accuracy
difference is above -0.3 points.

## 2. What changed in v2, in one paragraph

The reviewer found two blocking errors. (B1) The usefulness U, which drives E5b and E5c, was a 2-point
trapezoid. On planted it was badly wrong for the first ~1500 steps: its sum over layers was up to 50x the
true guide-loss change, sometimes with the wrong sign. v2 computes U as an exact line integral and checks
that the sum over layers equals the measured guide-loss change. (B2) The pre-registered bottom-up freezing
control was degenerate: it froze layers 0-2 at initialization. v2 uses a non-degenerate bottom-up schedule
t_l = c (l + 1). I also added four exploratory arms after the review: a top-down fixed schedule, and three
"path" arms that test how much the decisions depend on how U is integrated. Every arm was re-run. Arms
that do not use U reproduced v1 bit for bit.

## 3. Short answer

- **No arm improves accuracy (unchanged).** Against plain training on the same 80% of the data (B0), every
  pre-registered arm FAILS or is UNCLEAR. Against plain training on all the data (B1), every arm of the main
  study FAILS, by 0.65 to 4.6 points. Using 20% of the data as a guide costs more (B1 - B0 = +2.08 and +1.21 points) than
  any mechanism recovers.
- **The v1 claim "moving neurons against usefulness costs 1-1.5 points" does not hold on planted.** With an
  exact U, realloc minus realloc_inv is +0.92 [+0.11, +1.81] on digits10 (WORKS), but +0.51 [-0.07, +1.06]
  on planted (UNCLEAR; v1 said +1.09 WORKS). Following usefulness shows no gain over random moves
  (digits10 -0.25 FAILS, planted +0.04 UNCLEAR).
- **E5c freezing: compute mark UNCLEAR on both tasks (unchanged).** It saves 93% / 91% of weight-gradient
  work at -0.36 / -0.30 points, but the CIs reach below -0.3. On planted, the exact U costs about 23
  guide-gradient evaluations per 10 steps. Net of that cost, the total-compute saving is only 3.5%.
- **The repaired control changes the E5c control verdict on digits10.** Freeze minus the bottom-up control
  is +0.25 [+0.11, +0.42] on digits10 (FAILS by the 0.5 mark; v1 said +19.08 WORKS) and +3.06 [+1.71, +4.41]
  on planted (WORKS).
- **The order of freezing explains E5c on planted, not the usefulness signal.** A fixed top-down schedule
  (exploratory, no usefulness, no guide gradients) at the same saving does at least as well as `freeze`:
  freeze minus top-down is -0.85 [-2.00, +0.23]. Top-down minus bottom-up is +3.91 [+2.90, +4.84] 10/0.
- **On planted, "which layer was most useful" is not well defined early in training.** Integrating U along
  the straight 10-step chord or along the actual SGD path gives the same total, but different per-layer
  splits. The first freeze decision and the first move agree in only 1 of 10 seeds. On digits10 they agree
  (10/10 and 7/10).

## 4. Setup

**Data.**
- `digits10`: `common.task_digits10(seed, n_train=300)`. Train 300, val 359, test 360, 10 classes.
- `planted`: `common.task_planted(seed)`, first 500 of `Xtr`. Val 3000, test 20000, binary, 1:1.
- Guide split: 20% of the train set (60 / 100 examples), from the seeded permutation
  `default_rng(50000 + seed)`. The rest is called train-minus-guide (240 / 400 examples).
- The guide is used only to measure usefulness. Val is used only for selection. The planted
  sub-population id `g` was never used.

**Network and trainer (all arms).**
- `common.MLP` with 4 hidden layers of 48 ReLU units: 10,666 parameters on digits10, 8,113 on planted.
- SGD with momentum 0.9, batch 32, constant LR, no weight decay.
- Steps were chosen for B0 on val (tuning seeds 100-102) from {1500, 3000}: **3000** on both tasks. Every
  arm uses 3000 steps.
- Each arm picks its own LR from {0.01, 0.03, 0.1} by mean val accuracy over the tuning seeds. Ties go to
  the smaller LR. The chosen LR is 0.03 everywhere, except `scale` on planted (0.01).

**Symbols.** Layer l means the weight and bias of the l-th Linear layer. l = 0..3 are hidden, l = 4 is the output.
- `theta_l`: the parameters of layer l. `theta` without an index means all layers.
- `L_guide(theta)`: the mean loss on the whole guide split.
- `g_guide,l(theta)`: the gradient of `L_guide` with respect to `theta_l`.
- `g_tr64,l`: the same gradient on 64 random train-minus-guide examples.
- `cos_l = cos(g_tr64,l, g_guide,l)`, computed every 10 steps (E5a).
- A **block** is 10 SGD steps [t, t+10]. Let `dtheta = theta(t+10) - theta(t)`.
- **Usefulness of layer l in a block (v2):**
  `U_l = - integral from s=0 to 1 of g_guide,l(theta(t) + s dtheta) . dtheta_l ds`.
  It is the part of the guide-loss decrease that comes from layer l's own movement, measured along the
  straight line ("chord") from theta(t) to theta(t+10). Positive means layer l's movement lowered the guide loss.
- **Completeness:** `sum over l of U_l = L_guide(theta(t)) - L_guide(theta(t+10))`, the measured guide-loss
  decrease. This holds exactly for the true integral. The code checks it in every block.
- The usefulness of a window (100 steps for E5c, 300 for E5b) is the sum of U_l over its blocks.
- **Path version (exploratory arms `*_path`):** the same integral, but along the actual SGD path. Each SGD
  step is a straight segment, so U_l is summed over the 10 per-step segments instead of 1 chord.

**How U is computed (v2).** Gauss-Legendre quadrature with 8 nodes on the chord. If the completeness
residual of a block exceeds 1e-4 + 1% of the measured change, the chord is split into 2, 4, then 8 pieces
(at most 64 nodes). The path arms use 4 nodes per SGD step with the same refinement (tolerance 1e-5 + 1%
per step). These tolerances were set before any final run. The diagnostic in section 7 confirmed that the
decisions then match a 64-node reference.

**Arms** (script `code/e5_training.py`). Rows marked *exploratory* were added after the review and are not pre-registered.

| arm | what it does |
|---|---|
| `plain_tmg` (B0) | plain training on train-minus-guide. Also the E5b "fixed net" control |
| `plain_full` (B1) | plain training on the full train set (equal data) |
| `gate` (E5a) | for the next 10 steps, layer l's LR is multiplied by 1[cos_l > 0]. A gated-off layer also skips its momentum update |
| `scale` (E5a) | layer l's LR is multiplied by (1 + cos_l) |
| `randgate` (E5a control) | layer l is paused for a 10-step block with probability p_l, p_l = gate's paused fraction on the tuning seeds: digits10 [0.60, 0.67, 0.72, 0.62, 0.53]; planted [0.38, 0.40, 0.55, 0.73, 0.78] |
| `realloc` (E5b) | every 300 steps (9 moves), move 4 neurons from the hidden layer with the lowest window U to the one with the highest |
| `realloc_rand` (E5b control) | the same with a random ordered pair of distinct hidden layers |
| `realloc_inv` (E5b control) | from the highest-U to the lowest-U layer |
| `freeze` (E5c) | U_l over 100-step windows. From the 2nd window on, freeze layer l once its window U < 0.1 x its running peak |
| `freeze_fixed` (E5c control, **repaired**) | fixed bottom-up schedule t_l = c (l + 1), with c set so that the saving equals freeze's tuning-seed mean (0.933 / 0.917). Schedules: digits10 [80, 160, 240, 320, 390]; planted [90, 180, 270, 360, 460] |
| `freeze_td` (*exploratory*) | fixed top-down schedule t_l = c (5 - l), same saving. digits10 [290, 230, 170, 110, 60]; planted [390, 310, 230, 150, 80] |
| `realloc_path`, `realloc_inv_path`, `freeze_path` (*exploratory*) | as `realloc`, `realloc_inv`, `freeze`, but with the path version of U |

**E5b move mechanics (unchanged from v1).**
- Removal: the 4 source-layer neurons with the smallest `||W_out[:, j]|| x mean_x h_j(x)` (on the arm's train data) go. Their mean contribution is added to the next layer's bias.
- Addition: 4 neurons with incoming weights U(+-0.5 sqrt(6/fan_in)), zero bias and zero outgoing weights. The network function is unchanged (checked: max output change 0.0).
- The optimizer is rebuilt. Momentum buffers are sliced for kept rows and columns, and zero for new ones. Minimum width 8 (never reached).

**Compute accounting.** P_l = parameter count of layer l, P = sum of P_l. Plain training = 1.
- *Saving, weight-gradient units* (the brief's definition): sum over layers of P_l x (steps frozen) / (P x 3000).
- *Full backward saving*: also counts activation gradients. A frozen top layer still passes gradients down
  while any layer below it trains. Per example, plain backward costs 2P - P_0.
- *Total saving*: forward + full backward. A run stops when every layer is frozen. Per example, plain costs 3P - P_0.
- *Usefulness work*: every guide-gradient evaluation (guide examples x the same per-example costs), plus
  the forward passes that measure L_guide. "Net" savings subtract it.

**Seeds.** Tuning seeds 100-102. Final seeds 0-9 (10 seeds, no reduction). In the final runs, test is
read once per (arm, seed) under the v2 code. All differences are paired per seed: arm minus reference,
in accuracy points. The CI is a 95% percentile bootstrap over seeds (`common.paired_ci`). "w/l" = the
number of seeds the arm won / lost.

## 5. Commands, code identity, runtime

All from `research_ideas/partition_gradient/code`, each prefixed by
`OMP_NUM_THREADS=1 nice -n 15 /Users/<owner>/.venvs/orin/bin/python`:

```
e5_training.py smoke             > ../logs/e5v2_smoke.log 2>&1            # SMOKE PASS, EXIT 0
e5_ucheck.py planted 0,1,2       > ../logs/e5v2_ucheck_planted.log 2>&1   # guide split only; EXIT 0
e5_ucheck.py digits10 0,1,2      > ../logs/e5v2_ucheck_digits10.log 2>&1  # EXIT 0
e5_training.py all planted       > ../logs/e5v2_planted.log 2>&1          # background, EXIT 0
e5_training.py all digits10      > ../logs/e5v2_digits10.log 2>&1         # background, EXIT 0
e5_explore.py run digits10       > ../logs/e5v2_explore_digits10.log 2>&1 # background, EXIT 0
e5_explore.py run planted        > ../logs/e5v2_explore_planted.log 2>&1  # background, EXIT 0
e5_training.py report            > ../logs/e5v2_report.log 2>&1           # EXIT 0
e5_explore.py report             > ../logs/e5v2_explore_report.log 2>&1   # EXIT 0
e5_v2_summary.py                 > ../logs/e5v2_summary.log 2>&1          # EXIT 0
e5_diag.py                       > ../logs/e5v2_diag.log 2>&1             # val only; EXIT 0
e5_ucheck.py planted 0,1,2       > ../logs/e5v2_ucheck_planted_r2.log     # re-run under the final code; identical output
e5_ucheck.py digits10 0,1,2      > ../logs/e5v2_ucheck_digits10_r2.log    # identical output
```

Before the re-runs I renamed `results/e5_training.jsonl`, `results/e5_explore.jsonl` and
`results/e5_training_smoke.jsonl` to `*_superseded_v1.jsonl`. Nothing was deleted. The v1 scripts are
kept verbatim in `code/superseded_v1/` (`e5_training.py` there still has identity a21eaa02d927729d).
`results/e5_training_smoke_v2pre.jsonl` holds my first v2 smoke run, made before I added the path arms.

**Code identity** (the Recorder's `code` field: sha256 of the listed files, first 16 hex characters):

| script | code identity | rows |
|---|---|---|
| `code/e5_training.py` (v2) | **f68c8411cf2bff3e** | `results/e5_training.jsonl`: 252 tune, 28 choice, 280 final (14 arms x 2 tasks x 10 seeds). `results/e5_training_smoke.jsonl`: 28 smoke rows |
| `code/e5_explore.py` (v2) | **d1ca2001f2abea78** (also covers e5_training.py) | `results/e5_explore.jsonl`: 108 tune, 12 choice, 340 final |
| `code/e5_ucheck.py` | **ccf551c3e471cec6** (final run). The first run's rows carry 4542ca1e733fda69 because e5_training.py changed afterwards (path arms added). The functions it uses did not change, and the output is identical | `results/e5_ucheck.jsonl`: 12 rows |
| `code/e5_v2_summary.py`, `code/e5_diag.py` | read-only reports, no rows | - |

**Runtime.**
- Smoke 1 min, usefulness diagnostic 4 min (twice).
- Main study 23:38:58-23:47:49 wall, two processes in parallel. Exploratory 23:45:48-23:50:22.
- CPU time inside runs: 931 s (main) and 305 s (exploratory). Total wall-clock of my runs: about 25 min.

Integrity: 280 main final rows, with no duplicate (task, arm, seed). No tune row has a test field. The
same holds for the 340 exploratory final rows.

## 6. Results (pre-registered arms and repaired control, final seeds 0-9, test accuracy)

### 6.1 Raw means

"Extra work" is the guide/probe gradient work in weight-gradient units, relative to plain training.

**digits10** (train 240 or 300, test 360)

| arm | LR | val % | test % | params (final) | extra work |
|---|---|---|---|---|---|
| plain_tmg (B0) | 0.03 | 88.86 | 88.72 | 10,666 | 0 |
| plain_full (B1) | 0.03 | 91.39 | 90.81 | 10,666 | 0 |
| gate | 0.03 | 88.97 | 88.83 | 10,666 | 0.39 |
| scale | 0.03 | 88.69 | 88.56 | 10,666 | 0.39 |
| randgate | 0.03 | 88.25 | 88.58 | 10,666 | 0 |
| realloc | 0.03 | 88.77 | 88.36 | 11,258 | 1.57 |
| realloc_rand | 0.03 | 88.80 | 88.61 | 10,616 | 0 |
| realloc_inv | 0.03 | 88.22 | 87.44 | 10,048 | 1.52 |
| freeze | 0.03 | 88.38 | 88.36 | 10,666 | 0.11 |
| freeze_fixed (repaired) | 0.03 | 88.19 | 88.11 | 10,666 | 0 |
| *freeze_td* | 0.03 | 88.44 | 88.31 | 10,666 | 0 |
| *realloc_path* | 0.03 | 88.83 | 88.28 | 11,463 | 7.87 |
| *realloc_inv_path* | 0.03 | 88.27 | 87.50 | 10,080 | 7.43 |
| *freeze_path* | 0.03 | 88.38 | 88.36 | 10,666 | 0.55 |

**planted** (train 400 or 500, test 20,000; Bayes accuracy 97%)

| arm | LR | val % | test % | params (final) | extra work |
|---|---|---|---|---|---|
| plain_tmg (B0) | 0.03 | 79.43 | 79.28 | 8,113 | 0 |
| plain_full (B1) | 0.03 | 80.45 | 80.49 | 8,113 | 0 |
| gate | 0.03 | 79.96 | 79.74 | 8,113 | 0.51 |
| scale | 0.01 | 79.75 | 79.46 | 8,113 | 0.51 |
| randgate | 0.03 | 79.34 | 79.32 | 8,113 | 0 |
| realloc | 0.03 | 79.49 | 79.43 | 8,693 | 4.61 |
| realloc_rand | 0.03 | 79.52 | 79.40 | 8,013 | 0 |
| realloc_inv | 0.03 | 79.03 | 78.93 | 7,695 | 5.70 |
| freeze | 0.03 | 79.02 | 78.98 | 8,113 | 0.66 |
| freeze_fixed (repaired) | 0.03 | 76.11 | 75.92 | 8,113 | 0 |
| *freeze_td* | 0.03 | 80.36 | 79.83 | 8,113 | 0 |
| *realloc_path* | 0.03 | 79.55 | 79.35 | 8,639 | 23.6 |
| *realloc_inv_path* | 0.03 | 79.36 | 79.09 | 7,320 | 22.8 |
| *freeze_path* | 0.03 | 78.17 | 78.03 | 8,113 | 2.44 |

LR 0.1 was never chosen. At LR 0.1, val accuracy was near chance for every arm (digits10 0.08-0.12,
planted 0.50-0.54), except the short fixed schedules, which train for only a few hundred steps: digits10
`freeze_td` 0.25; planted `freeze_fixed` 0.58 and `freeze_td` 0.65.

### 6.2 Paired test differences, points: mean [95% CI] w/l, verdict by the H5 gain mark

**digits10**

| arm | vs B0 plain_tmg | vs B1 plain_full | vs own control |
|---|---|---|---|
| plain_full | +2.08 [+1.44, +2.78] 10/0 WORKS | - | - |
| gate | +0.11 [-0.25, +0.47] 5/3 **FAILS** | -1.97 [-2.72, -1.25] 0/9 FAILS | vs randgate +0.25 [-0.89, +1.31] 6/4 UNCLEAR |
| scale | -0.17 [-0.67, +0.28] 4/3 **FAILS** | -2.25 [-2.83, -1.67] 0/10 FAILS | vs randgate -0.03 [-1.06, +1.00] 5/4 UNCLEAR |
| randgate | -0.14 [-1.31, +1.08] 4/6 UNCLEAR | -2.22 [-3.00, -1.31] 1/9 FAILS | - |
| realloc | -0.36 [-0.72, -0.00] 2/6 **FAILS** | -2.44 [-3.31, -1.67] 0/10 FAILS | vs realloc_rand -0.25 [-0.83, +0.25] 4/5 FAILS; vs realloc_inv +0.92 [+0.11, +1.81] 6/3 WORKS |
| realloc_rand | -0.11 [-0.53, +0.31] 3/5 FAILS | -2.19 [-2.83, -1.67] 0/10 FAILS | - |
| realloc_inv | -1.28 [-1.92, -0.67] 1/9 FAILS | -3.36 [-3.94, -2.81] 0/10 FAILS | vs realloc_rand -1.17 [-1.97, -0.44] 1/8 |
| freeze | -0.36 [-0.78, +0.00] 2/6 **FAILS** (gain) | -2.44 [-3.36, -1.58] 0/9 FAILS | vs freeze_fixed +0.25 [+0.11, +0.42] 6/0 FAILS |
| freeze_fixed | -0.61 [-1.06, -0.19] 1/8 FAILS | -2.69 [-3.64, -1.81] 0/10 FAILS | - |

**planted**

| arm | vs B0 plain_tmg | vs B1 plain_full | vs own control |
|---|---|---|---|
| plain_full | +1.21 [+0.45, +1.93] 8/2 WORKS | - | - |
| gate | +0.46 [+0.01, +0.87] 8/2 **UNCLEAR** | -0.75 [-1.36, -0.22] 3/7 FAILS | vs randgate +0.42 [-0.58, +1.53] 6/4 UNCLEAR |
| scale | +0.18 [-0.38, +0.68] 6/4 **UNCLEAR** | -1.03 [-1.80, -0.31] 3/7 FAILS | vs randgate +0.13 [-0.91, +1.34] 3/7 UNCLEAR |
| randgate | +0.04 [-0.97, +0.97] 6/4 UNCLEAR | -1.16 [-2.44, +0.02] 2/8 FAILS | - |
| realloc | +0.15 [-0.51, +0.74] 7/3 **UNCLEAR** | -1.05 [-2.20, -0.09] 3/7 FAILS | vs realloc_rand +0.04 [-0.53, +0.68] 4/6 UNCLEAR; vs realloc_inv +0.51 [-0.07, +1.06] 6/4 UNCLEAR |
| realloc_rand | +0.12 [-0.34, +0.56] 5/5 UNCLEAR | -1.09 [-2.06, -0.18] 2/8 FAILS | - |
| realloc_inv | -0.35 [-0.78, +0.07] 4/6 FAILS | -1.56 [-2.45, -0.69] 2/8 FAILS | vs realloc_rand -0.47 [-1.12, +0.19] 4/6 |
| freeze | -0.30 [-1.37, +0.64] 5/5 **UNCLEAR** (gain) | -1.51 [-2.55, -0.39] 2/8 FAILS | vs freeze_fixed +3.06 [+1.71, +4.41] 9/1 WORKS |
| freeze_fixed | -3.36 [-4.52, -2.14] 0/10 FAILS | -4.56 [-5.28, -3.90] 0/10 FAILS | - |

### 6.3 E5b: where the neurons went (final seeds, means)

Final hidden widths, mean over seeds. Every run made 9 moves; none was skipped.

| task | arm | widths [l0, l1, l2, l3] | params (start) | main source / destination layer |
|---|---|---|---|---|
| digits10 | realloc | [69.6, 46.0, 36.4, 40.0] | 11,258 (10,666) | destination layer 0 in 64 of 90 moves |
| digits10 | realloc_rand | [49.2, 48.0, 47.2, 47.6] | 10,616 | - |
| digits10 | realloc_inv | [27.2, 52.0, 59.2, 53.6] | 10,048 | source layer 0 in 60 of 90 moves |
| planted | realloc | [62.8, 52.8, 49.6, 26.8] | 8,693 (8,113) | source layer 3 in 59, destination layer 0 in 53 of 90 moves |
| planted | realloc_rand | [49.2, 48.0, 47.2, 47.6] | 8,013 | - |
| planted | realloc_inv | [42.0, 43.2, 47.6, 59.2] | 7,695 | destination layer 3 in 38 of 90 moves |

**Caveat: parameter counts differ between the move arms.** realloc ends with 12-13% more parameters than
realloc_inv (+1,210 on digits10, +998 on planted), because layer 0 has the most inputs. This confounds the
realloc minus realloc_inv contrast. Across seeds, the parameter difference does not track the accuracy
difference (Spearman -0.41 on digits10, -0.04 on planted). A smaller net is not worse here either:
`small_fixed` 4 x [39] beats 4 x [48] by +0.67 [+0.46, +0.88] on planted (section 8C).

### 6.4 E5c: compute (seeds 0-9)

Savings are relative to plain training. "Net" subtracts the work spent measuring usefulness. The
compute mark is computed on the gross saving (the pre-registered unit), then on the net and total-net savings.

| task | arm | SGD steps run | saving, weight-grad | net | full backward | total (fwd+bwd) | total net | vs B0 | compute mark gross / net / total-net |
|---|---|---|---|---|---|---|---|---|---|
| digits10 | freeze | 200 | 0.933 | 0.822 | 0.933 | 0.933 | 0.817 | -0.36 [-0.78, +0.00] | **UNCLEAR** / UNCLEAR / UNCLEAR |
| digits10 | freeze_fixed | 390 | 0.933 | 0.933 | 0.937 | 0.913 | 0.913 | -0.61 [-1.06, -0.19] | UNCLEAR / UNCLEAR / UNCLEAR |
| planted | freeze | 390 | 0.912 | 0.254 | 0.895 | 0.886 | 0.035 | -0.30 [-1.37, +0.64] | **UNCLEAR** / UNCLEAR / FAILS |
| planted | freeze_fixed | 460 | 0.917 | 0.917 | 0.928 | 0.899 | 0.899 | -3.36 [-4.52, -2.14] | FAILS / FAILS / FAILS |

- Compute mark (SPEC gives only WORKS): WORKS needs saving >= 0.20 and CI lower bound > -0.3. I defined
  FAILS as saving < 0.20 or CI upper bound < -0.3, and UNCLEAR otherwise (unchanged from v1).
- digits10: every layer froze at step 200, the earliest check, in every seed. So `freeze` is exactly
  "stop all training at step 200".
- planted: median frozen_at per layer [350, 200, 250, 200, 200] (range 200-500). The output layer froze no
  later than layer 0 in 10/10 seeds, and strictly earlier in 6/10.
- The exact U is expensive on planted: 23.5 quadrature nodes per 10-step block on average, each a full
  guide gradient. That is why the net savings collapse there.

### 6.5 Verdicts for H5 (pre-registered arms)

| arm | digits10 vs B0 | planted vs B0 | vs B1 (both tasks) | H5 overall |
|---|---|---|---|---|
| E5a gate | FAILS (+0.11) | UNCLEAR (+0.46 [+0.01, +0.87]) | FAILS | **FAILS / UNCLEAR**. Fresh seeds give FAILS on planted (8A) |
| E5a scale | FAILS (-0.17) | UNCLEAR (+0.18) | FAILS | **FAILS / UNCLEAR** |
| E5b realloc | FAILS (-0.36) | UNCLEAR (+0.15 [-0.51, +0.74]) | FAILS | **FAILS / UNCLEAR**. No gain shown. Beats its inverse on digits10 only (+0.92 WORKS; planted +0.51 UNCLEAR) |
| E5c freeze, gain mark | FAILS (-0.36) | UNCLEAR (-0.30 [-1.37, +0.64]) | FAILS | **FAILS / UNCLEAR**. No gain shown |
| E5c freeze, compute mark | UNCLEAR (93% saved, CI to -0.78) | UNCLEAR (91% saved, CI to -1.37) | - | **UNCLEAR**. Net of the usefulness work, planted saves 3.5% of total compute (FAILS) |
| E5c freeze vs its pre-registered control | FAILS (+0.25 [+0.11, +0.42]) | WORKS (+3.06 [+1.71, +4.41]) | - | mixed. On planted, a fixed top-down schedule explains the gain (section 8B) |

## 7. How much does the way U is computed matter?

### 7.1 Accuracy diagnostic (`code/e5_ucheck.py`; guide split only, no val or test)

Along the plain trajectory (LR 0.03, 3000 steps, seeds 0-2 per task), every 10-step block got U by
several methods. The reference is a 64-node chord integral. The table gives the worst case over the 3 seeds.

| method | completeness residual per block, max | freeze checks equal to reference (29 per seed) | 300-step moves equal to reference (10 per seed) |
|---|---|---|---|
| v1 trapezoid, planted | 0.23 to 1.2 | 23-24 | 7 |
| v2 chord (adaptive, as used), planted | 2.5e-3 to 9.1e-3 | 27-29 | 10 |
| actual SGD path, planted | 5.3e-3 to 2.5e-2 | 21-24 | 7-9 |
| v1 trapezoid, digits10 | 0.75 to 1.2 | 29 | 9-10 |
| v2 chord (adaptive, as used), digits10 | 5.3e-3 to 7.4e-3 | 29 | 10 |
| actual SGD path, digits10 | 4.9e-4 to 3.6e-3 | 29 | 9-10 |

- The v2 chord method is accurate: per-layer errors against the reference are at most 6.8e-3 per 100-step window.
- The chord and the actual path give the **same total** but **different per-layer splits** on planted in
  the first ~900 steps. Example, seed 2, steps 0-300, U per hidden layer: path [0.16, 0.49, 0.15, -0.02],
  chord [0.31, 0.28, 0.19, 0.03]. The two agree to 3 decimals from about step 900 (seeds 1 and 2) or
  step 1800 (seed 0).
- The cause is that SGD with momentum takes large, curved steps early on planted. Both splits are valid
  attributions of the same loss change. "Which layer helped most" then depends on the path you integrate
  along. It is not a property of the layers alone.

### 7.2 The same question in the final runs (seeds 0-9)

| comparison (same trajectory up to the decision) | digits10 | planted |
|---|---|---|
| first freeze check (step 200): v2 chord vs path freeze the same layers | 10/10 | **1/10** |
| first move (step 300): v2 chord vs path pick the same (source, destination) | 7/10 | **1/10** |
| first freeze check: v2 chord vs v1 trapezoid | 10/10 | 3/10 |
| first move: v2 chord vs v1 trapezoid | 6/10 | 3/10 |

Outcomes of the path arms (exploratory), test points:

| comparison | digits10 | planted |
|---|---|---|
| realloc_path vs B0 | -0.44 [-0.94, +0.03] FAILS | +0.07 [-0.13, +0.28] FAILS |
| realloc_path - realloc_inv_path | +0.78 [-0.08, +1.64] UNCLEAR | +0.26 [-0.28, +0.86] UNCLEAR |
| realloc_inv_path - realloc_rand | -1.11 [-1.83, -0.33] | -0.31 [-1.07, +0.39] |
| freeze_path vs B0 | -0.36 [-0.78, +0.00] FAILS (identical to freeze) | -1.25 [-2.56, +0.10] FAILS |
| freeze_path - freeze_td | +0.06 [-0.14, +0.28] | -1.80 [-2.90, -0.74] 2/8 |
| freeze_path net total saving | 0.337 | -2.10 (the measurement alone costs about 3 plain runs) |

**Reading.** On digits10, every estimator gives the same story: layer 0 is the most useful, and moving
neurons out of it hurts (the inverse moves lose about 1.1-1.2 points to random moves). On planted, the
decisions depend on the estimator, and so does the realloc vs inverse contrast (v1 +1.09 WORKS, chord
+0.51 UNCLEAR, path +0.26 UNCLEAR). No estimator makes any arm beat B0 or B1.

### 7.3 Does usefulness rank layers consistently?

Argmax (most useful) and argmin over hidden layers, counted over seeds 0-9:

| task | window | estimator | argmax counts [l0, l1, l2, l3] | argmin counts |
|---|---|---|---|---|
| digits10 | steps 0-300 | chord | [9, 0, 0, 1] | [0, 4, 2, 4] |
| digits10 | steps 0-300 | path | [10, 0, 0, 0] | [0, 3, 2, 5] |
| planted | steps 0-300 | chord | [2, 3, 4, 1] | [4, 0, 2, 4] |
| planted | steps 0-300 | path | [2, 6, 2, 0] | [3, 0, 1, 6] |
| planted | steps 1500-2700 | chord | [8, 2, 0, 0] | [0, 0, 0, 10] |
| planted | steps 1500-2700 | path | [6, 2, 1, 1] | [3, 1, 0, 6] |

So: on digits10, layer 0 is the most useful early on (9-10/10). On planted the early ranking is not
consistent, and it differs between estimators. Late in training on planted, every layer's U is negative
(each layer's movement raises the guide loss: overfitting). The top hidden layer has the most negative U
(10/10 with the chord).

## 8. Exploratory follow-ups (NOT pre-registered; designed after seeing results)

Script `code/e5_explore.py` (v2), unchanged apart from the comparison columns. It reuses `e5_training.train`.

### 8A. Twenty fresh seeds (10-29) for E5a

E5a does not use U, so these runs reproduced v1 bit for bit (20/20 seeds per arm). Test differences vs plain_tmg:

| task | arm | seeds 10-29 | verdict | pooled seeds 0-29 | verdict | vs randgate, seeds 10-29 |
|---|---|---|---|---|---|---|
| digits10 | plain_full | +1.83 [+1.17, +2.53] 16/2 | WORKS | +1.92 [+1.43, +2.43] | WORKS | - |
| digits10 | gate | -0.21 [-0.49, +0.04] 6/8 | FAILS | -0.10 [-0.33, +0.11] | FAILS | +0.50 [-0.18, +1.17] |
| digits10 | scale | -0.13 [-0.61, +0.39] | FAILS | -0.14 [-0.50, +0.24] | FAILS | +0.58 [-0.18, +1.35] |
| digits10 | randgate | -0.71 [-1.29, -0.13] | FAILS | -0.52 [-1.07, +0.06] | FAILS | - |
| planted | plain_full | +0.99 [+0.49, +1.46] 15/5 | WORKS | +1.06 [+0.65, +1.45] | WORKS | - |
| planted | gate | +0.05 [-0.31, +0.41] 11/8 | FAILS | +0.19 [-0.10, +0.47] | FAILS | +0.09 [-0.42, +0.65] |
| planted | scale | -0.22 [-0.60, +0.13] | FAILS | -0.09 [-0.40, +0.21] | FAILS | -0.19 [-0.63, +0.36] |
| planted | randgate | -0.04 [-0.63, +0.49] | FAILS | -0.01 [-0.53, +0.47] | FAILS | - |

The planted gate's +0.46 on seeds 0-9 does not replicate. Caveat on the control: randgate matches gate's
pause rates only on average (measured on tuning seeds), and its pauses are spread evenly in time, while
gate's pauses come mostly late in training. It is a weak control, but gate shows no gain over B0 anyway.

### 8B. E5c: what explains freezing? Order, not the usefulness signal

Same saving target as `freeze` (0.933 / 0.917). `stop_equal` stops every layer at the same step (200 / 250);
its LR was picked on val (0.03 / 0.01). `freeze0` uses threshold 0 instead of 10% of the peak.

| task | arm | SGD steps run | total saving, net | test % | vs B0 | compute mark (gross) |
|---|---|---|---|---|---|---|
| digits10 | freeze | 200 | 0.817 | 88.36 | -0.36 [-0.78, +0.00] | UNCLEAR |
| digits10 | freeze_fixed (bottom-up) | 390 | 0.913 | 88.11 | -0.61 [-1.06, -0.19] | UNCLEAR |
| digits10 | freeze_td (top-down) | 290 | 0.914 | 88.31 | -0.42 [-0.83, -0.03] | UNCLEAR |
| digits10 | stop_equal | 200 | 0.933 | 88.36 | -0.36 [-0.78, +0.00] | UNCLEAR |
| digits10 | freeze0 | 1540 | -0.029 | 88.67 | -0.06 [-0.44, +0.33] | UNCLEAR (total-net FAILS) |
| planted | freeze | 390 | 0.035 | 78.98 | -0.30 [-1.37, +0.64] | UNCLEAR |
| planted | freeze_fixed (bottom-up) | 460 | 0.899 | 75.92 | -3.36 [-4.52, -2.14] | FAILS |
| planted | freeze_td (top-down) | 390 | 0.886 | 79.83 | +0.55 [-0.17, +1.27] | **WORKS** (exploratory) |
| planted | stop_equal | 250 | 0.917 | 74.86 | -4.42 [-5.89, -3.00] | FAILS |
| planted | freeze0 | 450 | -0.058 | 79.20 | -0.08 [-1.17, +0.83] | UNCLEAR (net and total-net FAIL) |

Paired differences, test points:

| comparison | digits10 | planted |
|---|---|---|
| freeze - freeze_td | +0.06 [-0.14, +0.28] 2/3 | -0.85 [-2.00, +0.23] 4/6 |
| freeze - stop_equal | +0.00 (identical) | +4.12 [+2.91, +5.09] 9/1 |
| freeze_td - stop_equal | -0.06 [-0.28, +0.14] | +4.97 [+3.56, +6.41] 10/0 |
| freeze_td - freeze_fixed | +0.19 [-0.06, +0.50] | +3.91 [+2.90, +4.84] 10/0 |
| freeze0 - freeze | +0.31 [+0.08, +0.61] 5/0 | +0.22 [-0.17, +0.77] |

**Reading.**
- digits10: all schedules land within 0.3 points of each other. Learning is over in about 200 steps.
- planted: the order of freezing matters a lot. Top-down (output first) beats bottom-up by 3.9 points and
  a uniform stop by 5.0 points, at the same gross saving.
- `freeze` beats the uniform stop by 4.1 points, but not at equal compute: net of the usefulness work it
  saves 3.5% of total compute, against 91.7% for the uniform stop. A fixed top-down schedule needs no
  usefulness signal and no guide gradients. It does at least as well as `freeze` (+0.85 points, CI
  [-0.23, +2.00]).
- So the v1 claim "usefulness-based freezing beats a uniform stop at equal compute, the one positive
  signal" is withdrawn. The useful lesson is the top-down order. Usefulness found that order only roughly
  (layer 0 froze last, or tied for last, in 7/10 seeds; the output layer never froze after layer 0), and
  at high cost.

### 8C. Compression during training, guided by usefulness

E5b without the "add" step. Every 300 steps, remove 4 neurons from one hidden layer (36 of 192 by the end).
`prune_low` cuts from the lowest-U layer, `prune_high` from the highest-U layer, `prune_rand` from a random
layer. `small_fixed` is a uniform 4 x [39] net (156 hidden neurons) trained from scratch.

| task | arm | LR | params (full: 10,666 / 8,113) | final widths | vs B0 (full size) | vs small_fixed |
|---|---|---|---|---|---|---|
| digits10 | prune_low | 0.03 | 7,854 | [44.4, 39.2, 38.8, 33.6] | -0.56 [-1.03, -0.19] FAILS | -0.75 [-1.92, +0.42] FAILS |
| digits10 | prune_high | 0.03 | 7,124 | [24.8, 42.8, 46.0, 42.4] | -1.39 [-2.19, -0.56] FAILS | -1.58 [-2.72, -0.44] FAILS |
| digits10 | prune_rand | 0.03 | 7,616 | [39.2, 40.8, 37.6, 38.4] | -0.36 [-0.78, +0.08] FAILS | -0.56 [-1.69, +0.64] UNCLEAR |
| digits10 | small_fixed | 0.03 | 7,615 | [39, 39, 39, 39] | +0.19 [-0.86, +1.25] UNCLEAR | - |
| planted | prune_low | 0.03 | 5,844 | [40.8, 41.2, 44.8, 29.2] | +0.26 [-0.26, +0.74] UNCLEAR | -0.42 [-0.91, +0.07] FAILS |
| planted | prune_high | 0.01 | 5,436 | [30.4, 34.0, 44.8, 46.8] | -1.50 [-1.99, -1.01] FAILS | -2.17 [-2.66, -1.68] FAILS |
| planted | prune_rand | 0.03 | 5,536 | [39.2, 40.8, 37.6, 38.4] | -0.33 [-1.12, +0.48] FAILS | -1.00 [-1.67, -0.33] FAILS |
| planted | small_fixed | 0.03 | 5,539 | [39, 39, 39, 39] | **+0.67 [+0.46, +0.88] 10/0 WORKS** | - |

| comparison | digits10 | planted |
|---|---|---|
| prune_low - prune_high | +0.83 [+0.22, +1.42] 8/2 WORKS | +1.75 [+1.05, +2.39] 9/1 WORKS |
| prune_low - prune_rand | -0.19 [-0.64, +0.31] FAILS | +0.58 [-0.20, +1.45] UNCLEAR |

**Reading.**
- Cutting the highest-U layer (mostly layer 0: 58/90 removals on digits10, 79/90 from layers 0-1 on
  planted) is the worst choice on both tasks. Cutting the lowest-U layer is clearly better than that.
- But cutting by usefulness is no better than cutting at random, and never better than a net trained at
  the small size from the start. On planted, the smaller net beats the full one: 4 x [48] overfits 400 examples.
- The owner's guess was that high-usefulness layers (or their neighbours) are the most compressible. Here
  it is the opposite: high-usefulness layers are the ones you must not cut. E3 tests this claim directly.

## 9. Observed facts vs interpretation

**Facts** (final seeds; val curves and cosines from `logs/e5v2_diag.log`, which reads val only):
- Train-guide cosine (E5a, unchanged from v1). On planted, mean cos_l falls with depth and time. In the
  last sixth of training it is [-0.00, -0.02, -0.15, -0.44, -0.73] for l0..l4. On digits10, |cos_l| < 0.07
  after the first sixth.
- Val accuracy of plain_tmg. digits10: 88.67 (step 500) to 88.86 (step 3000), almost flat. planted: 76.53
  (step 500), 79.26 (step 1500), 79.43 (step 3000).
- The exact U satisfies completeness: per 100- or 300-step window, |sum of U - measured change| is at most
  0.02, with a mean of 0.003, against a mean |change| of 0.22-0.28 (planted). v1's trapezoid was off by up
  to 1.7 (seed 0, steps 100-200: +1.74 against a measured +0.03).
- On planted, the chord and path versions of U disagree on the early decisions in 9 of 10 seeds.
- A fixed top-down freezing schedule matches or beats every usefulness-driven freezing arm.

**Interpretation.**
- In this regime the useful learning happens early: in the first ~200 steps on digits10 and ~1500 on
  planted. After that, any per-layer signal mostly tracks overfitting of a memorized training set.
- Per-layer usefulness is a fragile quantity exactly where it would be needed: in early training, where
  steps are large and the per-layer split of the loss change depends on the integration path.
- Where usefulness is stable (digits10, and late training on planted), it says "the first layer matters
  most, the top layers least". That is a fixed layer order. A fixed rule would probably capture it without
  any guide data (not tested).
- Accurate usefulness is expensive. Any method that spends it to save compute must count it.

## 10. Deviations from the SPEC, with reasons

1. **E5a (unchanged from v1).**
   - g_train is a fresh random 64-example batch from train-minus-guide, with its own RNG, so the minibatch
     order matches B0. It is not the current minibatch.
   - "Layer" = weight and bias of each Linear, including the output layer.
   - A gated-off layer gets no update and no momentum-buffer update (grad set to None).
   - randgate draws an independent Bernoulli per (layer, 10-step block).
2. **Usefulness (v2).** An exact line integral per 10-step block (adaptive Gauss-Legendre, completeness
   checked), not the brief's single end-point guide gradient times the 300-step change. The quantity is
   the one that first-order rule approximates. Tolerances are fixed constants, set before the final runs.
3. **E5b (unchanged).** Removal by ||w_out|| x mean activation with mean replacement into the next bias
   (not in the SPEC; the same for every move arm). New neurons: incoming U(+-0.5 sqrt(6/fan_in)), zero bias,
   zero outgoing weights. Optimizer rebuilt with sliced or zero-padded momentum. Minimum width 8 (never hit).
4. **E5c.**
   - Freeze checks start at the 2nd window: the first window defines the peak. If a layer's running peak
     is not positive, the literal rule "U < 0.1 x peak" is kept. This happened for 4 of 50 (layer, seed)
     pairs on planted at the first check, and 0 on digits10.
   - Saving counts weight and bias parameters (the brief's unit). v2 also reports full-backward, total and
     net savings (not in the SPEC).
   - A run stops when every layer is frozen.
   - The SPEC gives only the WORKS condition for the compute mark. FAILS = saving < 20% or CI upper bound
     < -0.3; UNCLEAR otherwise.
5. **E5c control (v2).** "A fixed bottom-up schedule with equal saving" is built as t_l = c (l + 1). The v1
   form froze layers at initialization (see section 13).
6. **Exploratory arms added after the review:** `freeze_td`, `realloc_path`, `realloc_inv_path`,
   `freeze_path`. They are tuned and run under the same protocol, and labelled exploratory everywhere. I
   designated the chord estimator as primary in the code before any v2 final run.
7. **Steps and LR.** Steps were chosen once for `plain_tmg` (3000 on both tasks) and used by every arm,
   including `plain_full`. Ties go to the smaller LR and to fewer steps.
8. **Normalization.** digits10 is normalized by `common.task_digits10` with the mean and std of all 300
   train inputs, guide included. This is the same for every arm.
9. **Test reads.** The v2 re-run read test again for the arms that do not use U, under the same
   (method, seed) as v1. Their values are bit-identical to v1. They were used only as a determinism check.
   No choice in v1 or v2 used test accuracy.
10. **Diagnostic seeds.** `e5_ucheck.py` ran on final seeds 0-2, but it reads only the guide split and the
    training trajectory (no val, no test).
11. No seed reduction: 10 final seeds, plus 20 fresh seeds in 8A.

## 11. Surprises

- **"Most useful layer" is path-dependent on planted.** Two exact integrations of the same loss change
  (chord vs actual SGD path) split it differently among layers early in training. They disagree on the
  first freeze set and the first move in 9 of 10 seeds.
- **Accurate usefulness costs about as much as it saves.** On planted, `freeze` saves 89% of total compute
  gross and 3.5% net. In the path version the measurement alone costs about three plain runs.
- **Freezing order matters a lot on planted.** Top-down beats bottom-up by 3.9 points (10/0) at the same
  saving. That is the reverse of the usual bottom-up practice (FreezeOut, Brock et al. 2017, from memory,
  unverified).
- **A top-down fixed schedule on planted reached the E5c compute mark** (+0.55 [-0.17, +1.27] at 88.6%
  total saving). It is exploratory and uses no usefulness.
- **Late in training on planted every layer has negative usefulness.** The top hidden layer is the most
  negative in 10/10 seeds.
- **A narrower net (4 x 39) beats 4 x 48 on planted by +0.67 points (10/0).** Data size, not capacity, is the bottleneck.

## 12. What I would test next

1. **Top-down freezing without a guide.** `freeze_td` needs no guide data, so it can train on all 500
   examples. Compare it with plain_full at the same saving. This is the cheapest candidate for a real gain.
2. **Fold the guide back in.** Use the guide only to make decisions, then train on all the data, or rotate
   which 20% is the guide (cross-fitting).
3. **A layer-index control for pruning.** "Never cut layer 0, cut the top first" as a fixed rule, against
   `prune_low`. If it matches, usefulness adds nothing beyond a layer order.
4. **Make usefulness path-stable.** Use a small LR warm-up, or measure U only after step ~1000, where the
   chord and the path agree. Then re-test E5b on planted.
5. **Finer-grained agreement.** Per-example or per-direction agreement, not per-layer: project out the part
   of the train gradient that conflicts with the guide gradient (gradient surgery / PCGrad, Yu et al. 2020;
   learning to reweight, Ren et al. 2018; both from memory, unverified). A label-noise regime with a clean
   guide would give gating something real to filter.

## 13. Corrections (review E5_r1)

**B1 (blocking, agreed): the usefulness estimator was inaccurate.**
- Issue: U_l was a 2-point trapezoid over 10-step blocks. On planted its sum over layers was up to 50x the
  measured guide-loss change, sometimes with the wrong sign. It changed 7/10 first freeze decisions and
  7/10 first moves on planted.
- Fix: `e5_training.py` now computes U_l as a straight-line integral per block (Gauss-Legendre, adaptive),
  and checks completeness in every block (`line_usefulness`, `grads_at`). The smoke test checks it against
  a 256-node reference and checks `grads_at` against module autograd (difference 0.0).
- Verification: seed 0 planted window 1 is now [0.124, 0.201, 0.040, 0.059, 0.028], against the reviewer's
  16-point [0.122, 0.202, 0.043, 0.059, 0.028]. The first freeze set is {1, 2, 3}, as the reviewer found.
  digits10 v2 numbers equal the reviewer's 8-point re-run exactly (realloc 88.36, realloc_inv 87.44).
- What changed: planted realloc minus realloc_inv went from +1.09 [+0.50, +1.78] WORKS to +0.51
  [-0.07, +1.06] UNCLEAR. Planted realloc vs B0 went from FAILS (+0.15 [-0.12, +0.40]) to UNCLEAR
  (+0.15 [-0.51, +0.74]). Planted freeze vs B0 (gain mark) went from FAILS (-0.57) to UNCLEAR (-0.30
  [-1.37, +0.64]). digits10 realloc vs B0 stays FAILS (-0.36). digits10 realloc minus realloc_inv stays
  WORKS (+0.92). Both E5c compute marks stay UNCLEAR.
- New finding beyond the review: even an exact U is path-dependent on planted early in training (section 7).
  I added exploratory path arms to measure what that does to the verdicts.

**B2 (blocking, agreed): the bottom-up control was degenerate.**
- Issue: t_l = t0 + l (T - t0)/L tied the last layer to T = 3000. At a ~90% saving it had to freeze
  layers 0-2 at step 0.
- Fix: `lin_sched` builds t_l = c (l + 1) (bottom-up) and t_l = c (L - l) (top-down), with c solved for the
  target saving. The smoke test checks that no layer freezes at step 0 for targets from 0.1 to 0.95.
- What changed: freeze minus control on digits10 went from +19.08 WORKS to +0.25 [+0.11, +0.42] FAILS (the
  reviewer's run gave the same +0.25). On planted it went from +13.46 to +3.06 [+1.71, +4.41], still WORKS.
  The planted schedule differs from the reviewer's ([90, ..., 460] vs [120, ..., 580]), because the exact U
  raised freeze's saving target from 0.894 to 0.917.

**Non-blocking issues.**
1. *"+2.67 vs a uniform stop at equal compute" was overstated (agreed).* Withdrawn (section 8B). v2 reports
   net and total savings. Net of the usefulness work, `freeze` on planted saves 3.5% of total compute,
   against 91.7% for the uniform stop. The fixed top-down schedule the reviewer suggested is now an arm
   (`freeze_td`). It matches `freeze`: freeze minus freeze_td is -0.85 [-2.00, +0.23].
2. *Parameter counts differ between realloc and realloc_inv (agreed).* Now stated as a caveat next to the
   contrast (section 6.3), with the seed-level check.
3. *The saving counted only weight-gradient work (agreed).* Full-backward and total (forward + backward)
   savings are now recorded per run (`saving_bwd_full`, `saving_total`, `guide_total_rel`). The checks
   `train_cost_rel + saving = 1` (freeze arms) and saving 0 for plain runs pass in the smoke test.
4. *randgate is a weak control for gate (agreed).* Stated in 8A. Not re-designed: gate shows no gain over B0
   in any case, so a stronger control could not change the H5 verdict.
5. *gate and scale are not at equal compute (agreed).* Their extra work (+39% / +51%) is in table 6.1. It
   does not matter, because neither gains.
6. *"LR 0.1 diverged for every arm" was not quite right (agreed).* Corrected in 6.1.
7. *"Usefulness ranks layers consistently" does not hold on planted (agreed).* Replaced by section 7.3.
8. *e5_explore.py was edited after its runs (agreed, no effect).* The whole script was re-run under one
   identity (d1ca2001f2abea78).
9. *The compute mark's FAILS rule is my own (agreed).* Kept and documented (section 10, item 4).
10. *Reviewer note on reviewer scripts.* The scripts in `verify/E5_r1/` read `results/e5_training.jsonl`
    filtered by identity a21eaa02d927729d. Those rows are now in `results/e5_training_superseded_v1.jsonl`.
    I did not edit the reviewer's files.

No bug was found in `common.py`. Neither `common.py` nor `SPEC.md` was edited.

## 14. Superseded first run (v1, kept verbatim)

The text below is the first version of this report, unchanged except that every heading is demoted by
two levels. Its numbers come from `results/e5_training_superseded_v1.jsonl` (code a21eaa02d927729d) and
`results/e5_explore_superseded_v1.jsonl` (code 64b5595d8287ad4f). Sections 13 and 6-8 above say which of
its claims no longer hold.

### RESULT E5: using gradient "usefulness" while training

Written 2026-12-23. CPU only, 1 thread, `nice -n 15`. No internet. Prior work below is from memory and unverified.

#### 1. Question

The owner's idea 2: during backprop, record each layer's gradient. Find the layers whose updates help
most. Use that to "teach the model better", or to shrink it at no loss.

E5 asks this in a small-data regime, where overfitting exists. Three pre-registered uses (SPEC section E5):

- **E5a.** Gate or scale each layer's learning rate by how well its train gradient agrees with a held-out "guide" gradient.
- **E5b.** Every 300 steps, move 4 neurons from the least useful hidden layer to the most useful one.
- **E5c.** Freeze a layer once its usefulness falls below 10% of its peak. This saves backward compute.

**H5** (SPEC): an arm WORKS if it gains at least 0.5 points over its matching baseline (mean >= +0.5 and
95% CI lower bound > 0). It FAILS if the CI upper bound is < +0.5. Otherwise it is UNCLEAR. For E5c there
is an extra compute mark: it WORKS if it saves >= 20% of backward compute and the CI of the loss is below
0.3 points.

#### 2. Short answer

- **No arm improves accuracy.** H5 (accuracy) FAILS or is UNCLEAR for every arm against plain training on
  the same 80% of the data. Against plain training on all the data, every arm FAILS, by 0.75 to 3.6 points. The degenerate
  `freeze_fixed` control loses 15-22 points.
- **The guide data are worth more as training data.** Training on the full train set beats training on
  train-minus-guide by +2.08 points (digits10) and +1.21 points (planted). No usefulness mechanism
  recovers any of that.
- **E5c freezing saves 90-93% of backward weight-gradient compute.** It costs -0.36 points (digits10) and
  -0.57 points (planted). Its CIs do not rule out losses above 0.3 points, so the compute mark is UNCLEAR.
  On digits10 it is exactly "stop all training at step 200".
- **Usefulness does rank layers sensibly.** The first layer is the most useful and the top hidden layers
  the least. Moving neurons in the inverse direction costs about 1-1.5 points. Following usefulness is
  only as good as random moves or a fixed network.
- **Exploratory, not pre-registered:**
  - On 20 fresh seeds, the borderline E5a gate result on planted disappears: +0.05 [-0.31, +0.41].
  - On planted, usefulness-based freezing stops the top layers first. It beats a uniform stop at equal
    compute by +2.67 points [+1.30, +3.98].
  - Pruning the lowest-usefulness layer during training is better than pruning the highest-usefulness
    layer. It is no better than random pruning, and no better than a small net trained from scratch.

#### 3. Setup

**Data.**
- `digits10`: `common.task_digits10(seed, n_train=300)`. Train 300, val 359, test 360, 10 classes.
- `planted`: `common.task_planted(seed)`, first 500 of `Xtr`. Val 3000, test 20000, binary 1:1.
- Guide split: 20% of the train set (60 / 100 examples), chosen by seeded permutation
  `default_rng(50000 + seed)`. The rest is called train-minus-guide (240 / 400).
- The guide is used only to measure usefulness. Val is used only for selection. The sub-population id
  `g` of planted was never used.

**Network and trainer, all arms.**
- `common.MLP`, 4 hidden layers of 48 ReLU units. Parameters: 10,666 on digits10 and 8,113 on planted.
- SGD momentum 0.9, batch 32, constant LR, no weight decay.
- Steps chosen for the plain baseline on val (tuning seeds 100-102) from {1500, 3000}: **3000** on both
  tasks. Every arm uses 3000 steps.
- LR: each arm picks its own from {0.01, 0.03, 0.1} by mean val accuracy over tuning seeds. Ties go to
  the smaller LR.
- LR 0.1 diverged for every arm (val near chance). Chosen LR: 0.03 everywhere, except `scale` on planted
  (0.01) and `freeze_fixed` on planted (0.01).

**Symbols.** Layer l means the weight and bias of the l-th Linear layer: l = 0..3 are hidden, l = 4 is
the output.
- `theta_l`: the parameters of layer l.
- `g_guide,l`: the gradient of the mean loss on the whole guide split with respect to layer l.
- `g_tr64,l`: the same on 64 random train-minus-guide examples.
- `cos_l = cos(g_tr64,l, g_guide,l)`, computed every 10 steps.
- `U_l` (usefulness of layer l over a window): minus the sum over the window's 10-step blocks of
  `0.5 (g_guide,l(start) + g_guide,l(end)) . (theta_l(end) - theta_l(start))`. This is a trapezoid
  estimate of how much layer l's own movement lowered the guide loss. Positive means it helped. For a
  hidden layer it equals the sum over its neurons of the per-neuron quantity (incoming row and bias).

**Arms** (script `code/e5_training.py`):

| arm | what it does |
|---|---|
| `plain_tmg` (B0) | plain training on train-minus-guide. Also the E5b "fixed net" control |
| `plain_full` (B1) | plain training on the full train set (equal data) |
| `gate` (E5a) | for the next 10 steps, layer l's LR is multiplied by 1[cos_l > 0]. A gated-off layer also skips its momentum update (it is paused) |
| `scale` (E5a) | layer l's LR is multiplied by (1 + cos_l) |
| `randgate` (E5a control) | layer l is paused for a 10-step block with probability p_l. p_l = gate's per-layer paused fraction on tuning seeds: digits10 [0.60, 0.67, 0.72, 0.62, 0.53]; planted [0.38, 0.40, 0.55, 0.73, 0.78] |
| `realloc` (E5b) | every 300 steps (9 moves), move 4 neurons from the hidden layer with the lowest U to the one with the highest U |
| `realloc_rand` (E5b control) | the same, with a random ordered pair of distinct hidden layers |
| `realloc_inv` (E5b control) | from the highest-U layer to the lowest-U layer |
| `freeze` (E5c) | U_l over 100-step windows. From the 2nd window on, freeze layer l (requires_grad False) once U_l < 0.1 x (its running peak) |
| `freeze_fixed` (E5c control) | fixed bottom-up schedule, t_l = t0 + l (3000 - t0)/5 clipped to [0, 3000]. t0 is solved so that the saving equals freeze's tuning-seed mean (0.933 / 0.894). Resulting schedule: digits10 [0, 0, 0, 540, 1770]; planted [0, 0, 30, 1020, 2010] |

**E5b move mechanics.**
- Removal: the 4 neurons of the source layer with the smallest `||W_out[:, j]||_2 x mean_x h_j(x)`, on
  the arm's train data, are removed. Their mean contribution is added to the next layer's bias (mean
  replacement).
- Addition: 4 neurons go to the destination layer. Incoming weights are U(+-0.5 sqrt(6/fan_in)), bias
  is 0, and outgoing weights are 0, so the function is preserved exactly (checked: max output change 0.0).
- Optimizer: rebuilt as a new SGD with the same per-layer LRs. Momentum buffers are carried over: sliced
  for kept rows and columns, zeros for new ones.
- A move that would leave a layer under 8 units is skipped. This never happened.

**Compute accounting for E5c.**
- Saving = sum over layers of (layer parameter count x steps frozen) / (total parameters x 3000).
- Extra work = guide (and probe) examples x active parameters / (32 x total parameters x 3000). This is
  the cost of measuring usefulness, in the same units. It is reported separately and is not in the SPEC.

**Seeds.** Tuning seeds 100-102. Final seeds 0-9 (10, no reduction). Test is read once per (arm, seed)
in the final runs. All differences are paired per seed: arm minus reference, in accuracy points. CI =
95% percentile bootstrap over seeds (`common.paired_ci`). "w/l" = number of seeds the arm won / lost.

#### 4. Commands, code identity, runtime

All from `research_ideas/partition_gradient/code`, each prefixed by
`OMP_NUM_THREADS=1 nice -n 15 /Users/<owner>/.venvs/orin/bin/python`:

```
e5_training.py smoke          > ../logs/e5_smoke.log            # results/e5_training_smoke.jsonl
e5_training.py all digits10   > ../logs/e5_digits10.log 2>&1    # background, EXIT 0
e5_training.py all planted    > ../logs/e5_planted.log 2>&1     # background, EXIT 0
e5_training.py report         > ../logs/e5_report.log
e5_diag.py                    > ../logs/e5_diag.log             # val-only diagnostics, no training
e5_explore.py run digits10    > ../logs/e5_explore_digits10.log 2>&1   # background, EXIT 0
e5_explore.py run planted     > ../logs/e5_explore_planted.log 2>&1    # background, EXIT 0
e5_explore.py report          > ../logs/e5_explore_report.log
```

**Code identity** (the Recorder's `code` field: sha256 of the script plus `common.py`, first 16 hex characters):

| script | code identity | rows |
|---|---|---|
| `code/e5_training.py` | **a21eaa02d927729d** | `results/e5_training.jsonl`: 180 tune, 20 choice, 200 final. Also the 20 smoke rows in `results/e5_training_smoke.jsonl` |
| `code/e5_explore.py` | **64b5595d8287ad4f** at run time (the identity also covers e5_training.py) | `results/e5_explore.jsonl`: 108 tune, 12 choice, 340 final |

Only `report()` in `e5_explore.py` was edited after its runs: a dict-merge bug, and reading the identity
from the rows. Its current file identity is c7ec1252bcd5c882.

**Runtime.**
- Main study: 22:51:13-22:53:52 wall, two processes.
- Exploratory: 22:56:07-22:59:30 wall.
- Total CPU time inside runs: 318 s (main) + 398 s (exploratory). About 1 s per 3000-step run.

#### 5. Results (pre-registered, final seeds 0-9, test accuracy)

##### 5.1 Raw means

The "extra work" column is the weight-gradient work spent measuring usefulness, relative to plain training.

**digits10** (train 240 or 300, test 360)

| arm | LR | val % | test % | train % | extra work |
|---|---|---|---|---|---|
| plain_tmg (B0) | 0.03 | 88.86 | 88.72 | 100.00 | 0 |
| plain_full (B1) | 0.03 | 91.39 | 90.81 | 100.00 | 0 |
| gate | 0.03 | 88.97 | 88.83 | 100.00 | 0.39 |
| scale | 0.03 | 88.69 | 88.56 | 100.00 | 0.39 |
| randgate | 0.03 | 88.25 | 88.58 | 100.00 | 0 |
| realloc | 0.03 | 88.75 | 88.58 | 100.00 | 0.19 |
| realloc_rand | 0.03 | 88.80 | 88.61 | 100.00 | 0 |
| realloc_inv | 0.03 | 87.88 | 87.19 | 100.00 | 0.18 |
| freeze | 0.03 | 88.38 | 88.36 | 100.00 | 0.013 |
| freeze_fixed | 0.03 | 69.97 | 69.28 | 100.00 | 0 |

**planted** (train 400 or 500, test 20,000; Bayes accuracy 97%)

| arm | LR | val % | test % | train % | extra work |
|---|---|---|---|---|---|
| plain_tmg (B0) | 0.03 | 79.43 | 79.28 | 100.00 | 0 |
| plain_full (B1) | 0.03 | 80.45 | 80.49 | 99.86 | 0 |
| gate | 0.03 | 79.96 | 79.74 | 100.00 | 0.51 |
| scale | 0.01 | 79.75 | 79.46 | 100.00 | 0.51 |
| randgate | 0.03 | 79.34 | 79.32 | 99.02 | 0 |
| realloc | 0.03 | 79.40 | 79.43 | 99.78 | 0.33 |
| realloc_rand | 0.03 | 79.52 | 79.40 | 100.00 | 0 |
| realloc_inv | 0.03 | 78.45 | 78.34 | 99.70 | 0.30 |
| freeze | 0.03 | 78.91 | 78.71 | 96.33 | 0.032 |
| freeze_fixed | 0.01 | 65.10 | 65.25 | 91.25 | 0 |

##### 5.2 Paired test differences, points: mean [95% CI] w/l, then the verdict by the H5 gain mark

**digits10**

| arm | vs B0 plain_tmg | vs B1 plain_full | vs own control |
|---|---|---|---|
| plain_full | +2.08 [+1.44, +2.78] 10/0 WORKS | - | - |
| gate | +0.11 [-0.25, +0.47] 5/3 **FAILS** | -1.97 [-2.72, -1.25] 0/9 FAILS | vs randgate +0.25 [-0.89, +1.31] 6/4 UNCLEAR |
| scale | -0.17 [-0.67, +0.28] 4/3 **FAILS** | -2.25 [-2.83, -1.67] 0/10 FAILS | vs randgate -0.03 [-1.06, +1.00] 5/4 UNCLEAR |
| randgate | -0.14 [-1.31, +1.08] 4/6 UNCLEAR | -2.22 [-3.00, -1.31] 1/9 FAILS | - |
| realloc | -0.14 [-0.64, +0.42] 4/5 **FAILS** | -2.22 [-3.14, -1.33] 1/9 FAILS | vs realloc_rand -0.03 [-0.75, +0.67] 4/4 UNCLEAR; vs realloc_inv +1.39 [+0.53, +2.28] 7/2 WORKS |
| realloc_rand | -0.11 [-0.53, +0.31] 3/5 FAILS | -2.19 [-2.83, -1.67] 0/10 FAILS | - |
| realloc_inv | -1.53 [-2.17, -0.94] 0/10 FAILS | -3.61 [-4.25, -2.94] 0/10 FAILS | - |
| freeze | -0.36 [-0.78, +0.00] 2/6 **FAILS** (gain) | -2.44 [-3.36, -1.58] 0/9 FAILS | vs freeze_fixed +19.08 [+17.58, +20.72] 10/0 WORKS (control degenerate, see 5.4) |
| freeze_fixed | -19.44 [-21.03, -17.92] 0/10 FAILS | -21.53 [-22.72, -20.25] 0/10 FAILS | - |

**planted**

| arm | vs B0 plain_tmg | vs B1 plain_full | vs own control |
|---|---|---|---|
| plain_full | +1.21 [+0.45, +1.93] 8/2 WORKS | - | - |
| gate | +0.46 [+0.01, +0.87] 8/2 **UNCLEAR** | -0.75 [-1.36, -0.22] 3/7 FAILS | vs randgate +0.42 [-0.58, +1.53] 6/4 UNCLEAR |
| scale | +0.18 [-0.38, +0.68] 6/4 **UNCLEAR** | -1.03 [-1.80, -0.31] 3/7 FAILS | vs randgate +0.13 [-0.91, +1.34] 3/7 UNCLEAR |
| randgate | +0.04 [-0.97, +0.97] 6/4 UNCLEAR | -1.16 [-2.44, +0.02] 2/8 FAILS | - |
| realloc | +0.15 [-0.12, +0.40] 6/4 **FAILS** | -1.06 [-1.81, -0.27] 2/8 FAILS | vs realloc_rand +0.03 [-0.45, +0.56] 5/5 UNCLEAR; vs realloc_inv +1.09 [+0.50, +1.78] 8/2 WORKS |
| realloc_rand | +0.12 [-0.34, +0.56] 5/5 UNCLEAR | -1.09 [-2.06, -0.18] 2/8 FAILS | - |
| realloc_inv | -0.94 [-1.59, -0.48] 0/10 FAILS | -2.14 [-2.78, -1.46] 0/10 FAILS | - |
| freeze | -0.57 [-1.49, +0.32] 4/6 **FAILS** (gain) | -1.77 [-2.80, -0.68] 3/7 FAILS | vs freeze_fixed +13.46 [+11.90, +15.20] 10/0 WORKS (control degenerate) |
| freeze_fixed | -14.03 [-15.67, -12.57] 0/10 FAILS | -15.24 [-16.82, -13.92] 0/10 FAILS | - |

##### 5.3 E5b: where the neurons went (final seeds, means)

Final hidden widths, mean over seeds. Every run made 9 moves, and none was skipped.

| task | arm | widths [l0, l1, l2, l3] | params (start) |
|---|---|---|---|
| digits10 | realloc | [68.8, 47.6, 37.2, 38.4] | 11,328 (10,666) |
| digits10 | realloc_rand | [49.2, 48.0, 47.2, 47.6] | 10,616 |
| digits10 | realloc_inv | [27.6, 52.8, 58.8, 52.8] | 10,082 |
| planted | realloc | [68.0, 54.8, 47.6, 21.6] | 8,776 (8,113) |
| planted | realloc_rand | [49.2, 48.0, 47.2, 47.6] | 8,013 |
| planted | realloc_inv | [29.6, 44.8, 46.4, 71.2] | 7,549 |

`realloc` builds a funnel: wide first layer, narrow top. In 62 of 90 digits10 moves and 58 of 90 planted
moves, the destination was layer 0. The parameter count rises because layer 0 has the most inputs.

##### 5.4 E5c: compute

| task | arm | saving (gross) | saving net of the guide-gradient work | frozen_at per layer [l0..l4], median (min-max) | vs B0, points | compute mark |
|---|---|---|---|---|---|---|
| digits10 | freeze | 0.933 (all seeds) | 0.920 | [200, 200, 200, 200, 200] in every seed | -0.36 [-0.78, +0.00] | **UNCLEAR** |
| digits10 | freeze_fixed | 0.933 | 0.933 | [0, 0, 0, 540, 1770] | -19.44 [-21.03, -17.92] | FAILS |
| planted | freeze | 0.902 (0.851-0.933) | 0.870 | [350, 300, 250, 200, 200] (200-500) | -0.57 [-1.49, +0.32] | **UNCLEAR** |
| planted | freeze_fixed | 0.894 | 0.894 | [0, 0, 30, 1020, 2010] | -14.03 [-15.67, -12.57] | FAILS |

Compute mark: WORKS needs saving >= 0.20 and CI lower bound > -0.3. FAILS if saving < 0.20 or CI upper
bound < -0.3. The saving is ample, but both CIs reach below -0.3, so both are UNCLEAR.

The pre-registered bottom-up control is **degenerate** at a 90% saving. To match that saving, bottom-up
freezing must freeze the first 2-3 layers at initialization, which leaves them as random features. Its
14-19 point loss says little about usefulness. Section 6B adds a fairer control.

##### 5.5 Verdicts for H5 (pre-registered)

| arm | digits10 vs B0 | planted vs B0 | vs B1 (both tasks) | H5 overall |
|---|---|---|---|---|
| E5a gate | FAILS (+0.11) | UNCLEAR (+0.46 [+0.01, +0.87]) | FAILS | **FAILS / UNCLEAR**. No gain shown. Fresh seeds give FAILS on planted (6A) |
| E5a scale | FAILS (-0.17) | UNCLEAR (+0.18) | FAILS | **FAILS / UNCLEAR** |
| E5b realloc | FAILS (-0.14) | FAILS (+0.15) | FAILS | **FAILS**. It does beat its inverse (+1.39, +1.09: WORKS) |
| E5c freeze, gain mark | FAILS (-0.36) | FAILS (-0.57) | FAILS | **FAILS** |
| E5c freeze, compute mark | UNCLEAR (93% saved, -0.36 [-0.78, 0.00]) | UNCLEAR (90% saved, -0.57 [-1.49, +0.32]) | - | **UNCLEAR** |

#### 6. Exploratory follow-ups (NOT pre-registered; designed after seeing section 5)

Script: `code/e5_explore.py`. It reuses `e5_training.train` unchanged and overrides constants inside its
own process. Parts B and C tune LR on tuning seeds in the same way. As a determinism check, it re-ran
`plain_tmg` on seeds 0-9: the test accuracy was identical in 10/10 seeds on both tasks. These re-reads
of test were not used for any choice.

##### 6A. Twenty fresh seeds (10-29) for E5a

These use the main study's LR and p_off, with no re-tuning. Test differences vs plain_tmg:

| task | arm | seeds 10-29 | verdict | pooled seeds 0-29 | verdict | vs randgate, seeds 10-29 |
|---|---|---|---|---|---|---|
| digits10 | plain_full | +1.83 [+1.17, +2.53] 16/2 | WORKS | +1.92 [+1.43, +2.43] | WORKS | - |
| digits10 | gate | -0.21 [-0.49, +0.04] 6/8 | FAILS | -0.10 [-0.33, +0.11] | FAILS | +0.50 [-0.18, +1.17] |
| digits10 | scale | -0.13 [-0.61, +0.39] | FAILS | -0.14 [-0.50, +0.24] | FAILS | +0.58 [-0.18, +1.35] |
| digits10 | randgate | -0.71 [-1.29, -0.13] | FAILS | -0.52 [-1.07, +0.06] | FAILS | - |
| planted | plain_full | +0.99 [+0.49, +1.46] 15/5 | WORKS | +1.06 [+0.65, +1.45] | WORKS | - |
| planted | gate | +0.05 [-0.31, +0.41] 11/8 | FAILS | +0.19 [-0.10, +0.47] | FAILS | +0.09 [-0.42, +0.65] |
| planted | scale | -0.22 [-0.60, +0.13] | FAILS | -0.09 [-0.40, +0.21] | FAILS | -0.19 [-0.63, +0.36] |
| planted | randgate | -0.04 [-0.63, +0.49] | FAILS | -0.01 [-0.53, +0.47] | FAILS | - |

The planted gate's +0.46 on seeds 0-9 did not replicate. Gating by gradient agreement gives no gain here.

##### 6B. A fairer E5c control, and a threshold sensitivity

- `stop_equal`: plain training on train-minus-guide, with every layer stopped at the same step and the
  same saving as `freeze`. That is round((1 - 0.933) x 3000) = 200 steps on digits10 and 320 on planted.
  LR picked on val: 0.03 and 0.01.
- `freeze0`: E5c with threshold 0 instead of 10% of peak. A layer freezes once its own movement made the
  guide loss worse over a window.

| task | arm | saving | vs plain_tmg | compute mark | vs freeze |
|---|---|---|---|---|---|
| digits10 | stop_equal | 0.933 | -0.36 [-0.78, +0.00] | UNCLEAR | **+0.00 (identical in every seed)** |
| digits10 | freeze0 | 0.802 | -0.06 [-0.44, +0.33] | UNCLEAR | +0.31 [+0.08, +0.61] 5/0 |
| planted | stop_equal | 0.893 | -3.24 [-4.27, -2.23] 0/10 | FAILS | **-2.67 [-3.98, -1.30] 1/9** |
| planted | freeze0 | 0.872 | -0.47 [-1.72, +0.55] | UNCLEAR | +0.09 [-1.01, +1.18] |

**Reading.**
- On digits10, `freeze` is plain early stopping at step 200. Every layer's U drops to about 1% of its
  first-window value in the second window (val diagnostics: `logs/e5_diag.log`).
- On planted, usefulness freezes the layers **top-down**: output first, first layer last (median
  frozen_at [350, 300, 250, 200, 200]). At equal compute this beats stopping everything together by
  about 2.7 points.
- This is the one positive signal for "usefulness while training" in E5. It is still not better than
  simply training longer.

##### 6C. Compression during training, guided by usefulness (the owner's idea 2, applied)

These are E5b's arms with the "add" step switched off. Every 300 steps, 4 neurons are removed from one
hidden layer: 36 of 192 hidden neurons by the end.
- `prune_low`: from the lowest-U layer.
- `prune_high`: from the highest-U layer.
- `prune_rand`: from a random layer.
- `small_fixed`: a uniform 4 x [39] net (156 hidden neurons) trained from scratch.

| task | arm | params (full: 10,666 / 8,113) | final widths | vs plain_tmg (full size) | vs small_fixed |
|---|---|---|---|---|---|
| digits10 | prune_low | 7,871 | [44.4, 40.4, 38.0, 33.2] | -0.58 [-1.03, -0.22] FAILS | -0.78 [-1.89, +0.33] |
| digits10 | prune_high | 7,161 | [25.6, 43.2, 45.6, 41.6] | -1.28 [-2.11, -0.42] FAILS | -1.47 [-2.67, -0.28] |
| digits10 | prune_rand | 7,616 | [39.2, 40.8, 37.6, 38.4] | -0.36 [-0.78, +0.08] FAILS | -0.56 [-1.69, +0.64] |
| digits10 | small_fixed | 7,615 | [39, 39, 39, 39] | +0.19 [-0.86, +1.25] UNCLEAR | - |
| planted | prune_low | 6,043 | [44.8, 45.6, 43.2, 22.4] | +0.16 [-0.25, +0.61] UNCLEAR | -0.51 [-0.94, -0.03] |
| planted | prune_high | 5,502 | [26.4, 37.2, 45.2, 47.2] | -0.25 [-0.73, +0.21] FAILS | -0.92 [-1.43, -0.42] |
| planted | prune_rand | 5,536 | [39.2, 40.8, 37.6, 38.4] | -0.33 [-1.12, +0.48] FAILS | -1.00 [-1.67, -0.33] |
| planted | small_fixed | 5,539 | [39, 39, 39, 39] | **+0.67 [+0.46, +0.88] 10/0 WORKS** | - |

Comparisons between the pruning arms:

| comparison | digits10 | planted |
|---|---|---|
| prune_low - prune_high | +0.69 [+0.14, +1.22] (WORKS) | +0.41 [+0.18, +0.69] 10/0 (UNCLEAR by the 0.5 mark) |
| prune_low - prune_rand | -0.22 [-0.64, +0.22] (FAILS) | +0.49 [-0.20, +1.24] (UNCLEAR) |

**Reading.**
- Usefulness says where **not** to cut: the high-usefulness first layer. Cutting it is the worst choice.
  Cutting the low-usefulness top layers is cheap.
- That is the opposite of "the high-usefulness layers (or their neighbours) are the most compressible".
  E3 tests that claim directly; this is a side observation.
- Guided pruning never beat a network trained at the small size from the start. On planted, the smaller
  net is even better than the full one: 4 x [48] overfits 400 examples.

#### 7. Observed facts vs interpretation

**Facts** (val diagnostics in `logs/e5_diag.log`, final seeds):
- Train-guide cosine. On planted, mean cos_l falls with depth and with time. In the last sixth of
  training it is [-0.00, -0.02, -0.15, -0.44, -0.73] for l0..l4. So the output layer's train gradient
  points against the guide gradient. On digits10, cos_l is near 0 for all layers after the first sixth
  (|cos| < 0.07), because the training loss is close to zero.
- The gate paused layers 39-80% of the time (per layer, mean over seeds), but a random pause at the same
  rates did about as well.
- Val accuracy of `plain_tmg` over training. digits10: 88.67 (step 500) -> 88.86 (step 3000), almost
  flat. planted: 76.53 (step 500) -> 79.26 (step 1500) -> 79.43 (step 3000).

**Interpretation.**
- In this regime the useful learning happens early: the first few hundred steps on digits10, about 1500
  on planted. After that, any per-layer signal is mostly noise around a memorized training set.
- A per-layer, all-or-nothing LR gate is too coarse to separate "generalizing" from "memorizing"
  directions. The conflict is per example and per direction, not per layer.
- The usefulness signal is real (it ranks layers consistently, and moving against it hurts). But it only
  helps relative to doing the wrong thing, not relative to plain training.

#### 8. Deviations from the SPEC, with reasons

1. **E5a.**
   - g_train is a fresh random 64-example batch from train-minus-guide, with its own RNG, so the
     minibatch order matches B0. It is not the current minibatch.
   - "Layer" = weight and bias of each Linear, including the output layer.
   - A gated-off layer gets no update **and** no momentum-buffer update (grad set to None). Otherwise the
     rejected gradients would be applied later through momentum.
   - randgate draws an independent Bernoulli per (layer, 10-step block).
2. **E5b.**
   - U uses the guide gradient every 10 steps (trapezoid, path-integrated), not a single end-point guide
     gradient times the 300-step change. This is the "documented equivalent" the task allows, and it is
     more accurate.
   - Removal uses ||w_out|| x mean activation on the arm's train data, plus mean replacement into the
     next bias. Mean replacement is not in the SPEC; it is applied equally to every move arm.
   - New neurons: incoming U(+-0.5 sqrt(6/fan_in)), zero bias, zero outgoing weights.
   - The optimizer is rebuilt with sliced or zero-padded momentum buffers. Minimum width 8 (never hit).
3. **E5c.**
   - Freezing checks start at the 2nd window: the first window defines the peak.
   - Saving counts weight and bias parameters.
   - A run stops early when every layer is frozen (the model can no longer change).
   - Usefulness-measurement overhead is also reported (not asked for in the SPEC).
   - The SPEC gives only the WORKS condition for the compute mark. I defined FAILS as saving < 20% or CI
     upper bound < -0.3, and UNCLEAR otherwise.
4. **E5c control.**
   - "Fixed bottom-up schedule with equal saving" was built as evenly spaced freeze steps, with t0 solved
     for freeze's tuning-seed mean saving.
   - At about 90% saving it is degenerate (layers frozen at initialization). A uniform-stop control was
     added as exploratory 6B.
5. **Steps and LR.** The steps were chosen once for `plain_tmg` (3000 on both tasks) and used by every
   arm, including `plain_full`. Ties in LR choice go to the smaller LR; ties in steps go to fewer steps.
6. **Normalization.** Digits10 is normalized by `common.task_digits10` with the mean and std of all 300
   train inputs, guide included. This is the same for every arm, so the comparisons are not affected.
7. **Section 6 is exploratory.** It was designed after seeing section 5. Its verdict words use the same
   marks but are not pre-registered.
8. **No common.py bug found.** Nothing in `common.py` or `SPEC.md` was edited.

#### 9. Surprises

- **Freezing on digits10 is just early stopping.** All 5 layers froze at step 200 in every seed, which
  is the earliest possible check. The training loss is near zero by then.
- **Planted freezes top-down,** the reverse of the usual bottom-up freezing (FreezeOut, Brock et al.
  2017, from memory, unverified). The order discovered by usefulness beat a uniform stop by 2.7 points.
- **The output layer's train gradient anti-aligns with the guide gradient on planted** (cos about
  -0.7 late in training). Yet pausing it 80% of the time did not help more than random pausing.
- **A narrower net (4 x 39) beat 4 x 48 on planted by +0.67 points, 10/0.** Capacity was not the
  bottleneck. The data size was.

#### 10. What I would test next

1. **Fold the guide back in.** Use the guide only to make decisions (freeze order, widths), then train on
   all the data with them. Or cross-fit: rotate which 20% is the guide. This removes the 1-2 point data
   cost that sank every arm.
2. **Fixed top-down freeze schedule.** Test the order alone: a fixed top-down schedule at the same saving.
   If it matches `freeze`, the order is the lesson and the online usefulness signal is not needed.
3. **Finer-grained agreement.** Per-example or per-direction agreement instead of per-layer: project out
   the component of the train gradient that conflicts with the guide gradient. This is like gradient
   surgery / PCGrad (Yu et al. 2020) and learning-to-reweight (Ren et al. 2018), both from memory,
   unverified.
4. **A regime with label noise** in the train split and a clean guide. Gradient conflict is then real,
   and gating has something to filter.
5. **Grow-on-usefulness from a small start.** Start at 4 x 24 and add neurons only where U is highest
   (Net2Net / GradMax-style growth, from memory, unverified). Compare against fixed nets of the final size.

## 15. Independent review, round 2 (note added by the lead; the text above is unchanged)
Reviewer's structured verdict: `verify/E5_r2/REVIEW_round2.json`. Reproduction exact (28 choices, 252
tune rows, 56 final rows, 7 exploratory runs); own U implementation reproduces all 40 first freeze and
move decisions and the chord-vs-path disagreement. **No blocking issue; every verdict follows the marks.**
Non-blocking points:
- One exact LR tie (planted `realloc_path`) was broken toward the larger LR against the documented rule.
  Re-run at 0.01: -0.61 vs B0 (still FAILS); its contrast with `realloc_inv_path` flips sign (+0.26 to
  -0.42) and stays UNCLEAR.
- The "accurate usefulness costs about as much as it saves" claim (net total saving 3.5% on planted)
  depends on the quadrature tolerance (1e-4 + 1%, about 23.5 nodes per 10-step block). A fixed 8-node rule
  would cost less; the claim should be read as "at this accuracy".
- The `freeze_td` compute-mark WORKS on planted (+0.55 [-0.17, +1.27]) is fragile and post hoc: the arm
  was added after round 1 had seen test results for a similar arm, on final seeds whose test split had
  already been read in v1, round 1 and v2. Only the positive exploratory claims (freeze_td, small_fixed)
  are at risk from this test reuse; every H5 verdict is null or negative.
- "Late in training on planted every layer's U is negative" holds for the seed mean only (all five
  layers negative in 6 of 10 seeds with the chord estimator).
