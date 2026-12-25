# RESULT E7c: choose the low-rank part with gradients before training (SPEC_E7.md, section E7c)

All runs CPU, 1 thread, `nice -n 15`, Python `~/.venvs/orin/bin/python` (torch 2.14.1), no downloads.
Every number below is printed by `code/e7c_analyze.py` (output in `logs/e7c_analyze.log`).

**Revised after review round 1** (`verify/E7c_r1/REVIEW.md`). The review found one blocking issue: on planted and
global this RESULT said the HC1 gain "comes with the gradient ranks". A control arm with random directions and no
gradient information gets the same gain once it spends the same share of the budget. I confirmed this with my own
runs (section 10). No pre-registered verdict changes. The stated explanation of the HC1 gain changes. All changes
are listed in section 10. Review round 2 (`verify/E7c_r2/REVIEW.md`) found no blocking issue; its two exploratory additions are in section 11.

## Verdicts (pre-registered)

| hypothesis | digits10 | planted | global |
|---|---|---|---|
| **HC1 (primary, beta 0.1)**: lora-gboth - lora-u | **WORKS** +1.2 [+0.4, +2.1] 8/10 | **WORKS** +1.1 [+0.1, +2.1] 7/10 | **WORKS** +2.5 [+1.5, +3.6] 10/10 |
| HC2 (beta 0.1): best gradient arm (val pick among arms 3-6) - small-dense | FAILS -1.1 [-2.0, -0.1] 3/10 (lora-galloc) | FAILS -3.3 [-4.7, -1.7] 1/10 (lora-ginit) | WORKS +0.7 [+0.3, +1.1] 8/10 (warm-proj) |
| HC3 (beta 0.1): warm-proj - lora-u | FAILS -75.6 [-84.9, -58.0] 1/10 | UNCLEAR +0.9 [-0.0, +1.7] 8/10 | WORKS +9.7 [+8.9, +10.3] 10/10 |

The pre-registered HC2 prediction (FAILS on planted and global, UNCLEAR on digits10) held on planted only.
The one HC2 WORKS (global) did not hold up cleanly: on fresh seeds 10-19 it was UNCLEAR, +0.6 [-0.1, +1.3]
7/10, and its recipe sits next to divergence (exploratory, sections 3 and 7).

## Key findings

1. HC1 WORKS on all three tasks at beta 0.1: +1.2 (digits10), +1.1 (planted), +2.5 (global) points.
2. On global the whole HC1 gain is matched by a control arm with no gradient information that spends the same
   budget: lora-ufill - lora-u is +3.7 [+3.0, +4.4] WORKS, and lora-gboth - lora-ufill is -1.2 [-2.0, -0.4] FAILS
   (exploratory, section 10).
3. On planted most of the HC1 gain is matched by the same control: lora-ufill - lora-u is +0.8 [+0.1, +1.3]
   WORKS, and the rest, lora-gboth - lora-ufill, is +0.4 [-0.7, +1.3] UNCLEAR.
4. At about equal spend the gradient ranks add nothing measurable: lora-galloc - lora-ufill is +0.2, +0.1 and
   -0.1 points, UNCLEAR on all three tasks.
5. On digits10, where lora-u already spends 99% of the budget, the HC1 gain comes with the gradient directions on
   seeds 0-9 (lora-ginit - lora-u +0.9 [+0.4, +1.6] WORKS). On fresh seeds 10-19 HC1 there is only
   +0.6 [-0.2, +1.3] UNCLEAR (exploratory).
6. HC2 WORKS only on global, with warm-proj (+0.7); it is UNCLEAR on fresh seeds (+0.6), and the same lr with
   8,000 steps diverged in 2 of 3 tuning seeds.
7. warm-proj with the factor split from the task instructions (the SPEC does not fix the split) diverges on
   digits10 in 9 of 10 final seeds (HC3 -75.6 FAILS). It is UNCLEAR on planted (+0.9) and WORKS on global (+9.7).
8. With an extended grid (exploratory, chosen after the results were known), lora-gboth beats the control on
   global by +1.0 [+0.2, +1.7]. There the gradient directions alone add +1.3 [+0.8, +1.8], against -1.5 on the
   pre-registered grid. So on global the sign of the direction effect depends on the recipe grid.
   **This did not replicate on fresh seeds** (review round 2, section 11). Same extended-grid picks, seeds
   10-19: lora-gboth - lora-ufill is -0.0 [-0.4, +0.3] FAILS, and the directions alone are +0.2 UNCLEAR. On
   seeds 0-19 pooled they are +0.5 UNCLEAR and +0.8 WORKS.
9. Pooled over seeds 0-19 on the pre-registered grid (review round 2, exploratory), the only clear gain from
   gradient information at equal spend is on digits10. There lora-u already fills the budget, so lora-ufill =
   lora-u. lora-gboth - lora-ufill is +0.9 [+0.3, +1.5] 14/20 WORKS, and lora-gboth - lora-galloc
   (directions, given gradient ranks) is +1.1 [+0.6, +1.6] 15/20 WORKS. Gradient ranks at equal spend
   (lora-galloc - lora-ufill) are -0.2 / +0.3 / -0.1 on digits10 / planted / global.

## 0. Symbols and set-up

- Differences d are test accuracy in points (x 100), paired over the final seeds 0-9: mean [95% percentile
  bootstrap CI over seeds] wins/n (`common.paired_ci`). Marks (SPEC_E7 section 0): WORKS if mean >= +0.5 and CI
  lower > 0; FAILS if CI upper < +0.5; UNCLEAR otherwise.
- Layer l has a weight matrix of m_l x n_l (outputs x inputs). The MLP has 5 hidden layers.
- beta: the budget as a fraction of the dense 5 x 64 net's weight values (21,120 on digits10, 17,728 on
  planted and global).
- w_s: the largest equal width of the 5 hidden layers whose weight values are <= beta x the dense values
  (E7b's small-dense rule). The budget of every LoRA arm is the small-dense net's weight values:
  sum_l r_l (m_l + n_l) <= that number. Budgets: beta 0.05: 990 (digits10, w_s 9) and 828 (planted, global,
  w_s 12); beta 0.1: 2,010 (w_s 15) and 1,674 (w_s 18). Biases are stored in full and not counted (SPEC rule);
  their counts are reported in section 5.
- Spend: the stored weight values of an arm, sum_l r_l (m_l + n_l), as a share of the budget.
- LoRA model: W_l = W0_l + U_l V_l. W0_l is the frozen start of `common.MLP(d_in, [64]*5, n_out, seed=s)`
  (the same W0 as the E6 nets). U_l is m_l x r_l, V_l is r_l x n_l, both trainable. Biases trainable, start at 0.
  Training stream `common.Batches(n, 64, s)`, SGD with momentum 0.9.
- Start statistics (arms 3-5): at W0, 50 minibatches of the separate stream `Batches(n, 64, 3000 + s)`, no
  update. G_l = mean of the per-batch gradients of the mean loss with respect to W_l. S_h = mean of h h^T over
  layer inputs h; S_g = mean of delta delta^T over per-example output gradients delta (as in
  `e6c_kfac.train_record`). A = S_h^1/2, B = S_g^1/2, each damped by 0.01 x its mean diagonal (`sqrt_pair`).
- Greedy allocation (E6d's rule, `e6d_alloc.greedy`): take singular components of the whitened matrix in order
  of sigma_k^2 / (m_l + n_l) until the budget is spent; every layer keeps rank >= 1.
- Arms (SPEC numbering): 1 `lora-u` uniform ranks, U = 0, V He-uniform (bound sqrt(6/n)); 2 `lora-u-beta`
  as 1 plus a trainable scalar per layer on W0 (init 1); 3 `lora-galloc` greedy ranks on the spectrum of
  B G_l A, U = 0, V He-uniform; 4 `lora-ginit` uniform ranks, rows of V = q_k^T A^-1 (q_k the top right
  singular vectors of B G_l A), each row rescaled to norm sqrt(2); 5 `lora-gboth` ranks of 3 and directions of
  4; 6 `warm-proj` (below); 7 `small-dense` (E7b's arm 14). Reference: post-hoc `seed+kfac-dW` with greedy
  allocation at the same budget, from E6a's base nets (`e6c_kfac.train_record`, E6a's recipes).
- Uniform ranks: the largest rho on a 0.005 grid with sum_l max(1, round(rho min(m_l, n_l))) (m_l + n_l) <= budget.
  Result: beta 0.05: rho 0.02, ranks [1, 1, 1, 1, 1, 1] on all tasks (714 values on digits10, 661 on the
  others); beta 0.1: digits10 rho 0.05, ranks [3, 3, 3, 3, 3, 1] (1,994 values); planted and global rho 0.035,
  ranks [1, 2, 2, 2, 2, 1] (1,173 values, 70% of the budget).
- `warm-proj`: train a plain `common.MLP` (seed s) for 10% of the steps at the arm's lr, record S_h and S_g over
  the last 30% of that warm-up, truncate B (W_warm - W0) A = P Sigma Q^T with greedy allocation to the budget,
  set U = B^-1 P_r Sigma_r^1/2 and V = Sigma_r^1/2 Q_r^T A^-1 (this split comes from the task instructions; the
  SPEC does not fix it), reset the base to W0 (the seed init), keep the warm-up biases, and train U, V and biases
  for the other 90% of the steps (fresh momentum, same stream continued).
- Control arms of the repair (exploratory, section 10): `lora-ufill` and `lora-ginit-fill` use the "fill" ranks:
  lora-u's uniform ranks, then one more rank per layer in passes from the input layer to the output layer while
  the cost fits. `lora-ufill` has random He-uniform V like lora-u (no gradient information); `lora-ginit-fill`
  has lora-ginit's gradient directions.
- Grids: LoRA arms and warm-proj lr {0.003, 0.01, 0.03, 0.1} x steps {4000, 8000}; small-dense
  lr {0.01, 0.03, 0.1} x steps {2000, 4000, 8000} (E7b's grid). Pick = best mean val over tuning seeds
  100-102; ties go to the first grid point. A tie happened only for warm-proj on digits10, where lr 0.003, 0.01
  and 0.03 all gave val 0.105 (every run failed), so lr 0.003 / 4000 steps was picked. Test read once per
  (arm, seed).

## 1. Commands, code identities, exit statuses

From `code/`, each as `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python <script> <args>`:

| step | command | records | code identity | exit |
|---|---|---|---|---|
| built-in checks | `e7c_run.py check` | `results/e7c_check.jsonl` (4 rows) | 85572ac237c840ea | 0 |
| post-hoc reference | `e7c_run.py ref` | `results/e7c_ref.jsonl` (150) | 825d17d5a7b9bbed (earlier e7c_run.py, see below) | 0 |
| tuning, primary | `e7c_run.py tune primary 0 2` and `... 1 2` | `results/e7c_tune_primary_s{0,1}.jsonl` (513 + 513) | 85572ac237c840ea | 0, 0 |
| finals, primary | `e7c_run.py final primary {0,1} 2` | `results/e7c_final_primary_s{0,1}.jsonl` (210 + 210) | 85572ac237c840ea | 0, 0 |
| tuning, exploratory | `e7c_run.py tune expl {0,1} 2` | `results/e7c_tune_expl_s{0,1}.jsonl` (144 + 144) | 85572ac237c840ea | 0, 0 |
| finals, exploratory | `e7c_run.py final expl {0,1} 2` | `results/e7c_final_expl_s{0,1}.jsonl` (60 + 60) | 85572ac237c840ea | 0, 0 |
| reference rerun | `python -c "... E.run_ref(C.Recorder('e7c_ref_rerun', E.CODE_PATHS))"` (in `e7c_pipeline.sh`) | `results/e7c_ref_rerun.jsonl` (150) | 85572ac237c840ea | 0 |
| comparator checks | `e7c_sdext.py {0,1} 2` | `results/e7c_sdext_s{0,1}.jsonl` (348 + 348) | 0a4e0147f50ed84b | 0, 0 |
| fresh seeds | `e7c_fresh.py` | `results/e7c_fresh.jsonl` (20) | b2b70cb377b13098 | 0 |
| repair: control arms, tuning | `e7c_fill.py tune {0,1} 2` | `results/e7c_fill_tune_s{0,1}.jsonl` (144 + 144) | 54dc79e74079a2d1 | 0, 0 |
| repair: control arms, finals | `e7c_fill.py final {0,1} 2` | `results/e7c_fill_final_s{0,1}.jsonl` (60 + 60) | 54dc79e74079a2d1 | 0, 0 |
| repair: fresh seeds 10-19 | `e7c_fill.py fresh {0,1} 2` | `results/e7c_fill_fresh_s{0,1}.jsonl` (90 + 90) | 54dc79e74079a2d1 | 0, 0 |
| repair: extended grid | `e7c_fill.py ext {0,1} 2` | `results/e7c_fill_ext_s{0,1}.jsonl` (245 + 245) | 54dc79e74079a2d1 | 0, 0 |
| analysis | `e7c_analyze.py` | `logs/e7c_analyze.log`, `figures/e7c_test_acc.{png,csv}`, `figures/e7c_fill_decomp.{png,csv}` | file sha256 eda6c36edff6c969 | 0 |

The phases after the primary tuning were chained by `code/e7c_pipeline.sh` (each phase starts only if both
shards ended with `EXIT 0`). The four repair phases were chained the same way by `code/e7c_fill_pipeline.sh`
(log `logs/e7c_fill_pipeline.log`, ends `pipeline done` and `EXIT 0`). Logs: `logs/e7c_*.log`, each ending in an
`EXIT` line. At most 2 of my python processes ran at a time. The code identity hashes `e7c_run.py`, `common.py`,
`e6c_kfac.py` and `e6d_alloc.py` (plus the script itself for `e7c_sdext.py`, `e7c_fresh.py` and `e7c_fill.py`).
`e7c_ref.jsonl` was written by an earlier version of `e7c_run.py` (before the exploratory arms, shard balancing and
the check fix were added); the rerun with the final code reproduced all 60 reference rows exactly (test, val and
ranks). `e7c_run.py` was not changed in the repair, so the identity 85572ac237c840ea still describes it.

**Superseded:** `results/superseded/e7c_check_v1_nan_compare.jsonl` (3 rows, log
`logs/e7c_check_v1_nan_compare.log`). That first check compared a diverged run with itself using plain equality,
so NaN != NaN marked it as failed. This was a bug in the check, not in the method. The check now treats NaN as
equal to NaN and also includes a non-diverging case. The repair moved no JSONL file: no record was wrong. The
analysis output from before the repair is kept as `logs/superseded/e7c_analyze_r0.log`. Sections 1-10 of the new
`logs/e7c_analyze.log` are identical to it, line for line, apart from its closing `figure:` and `EXIT` lines
(checked with `diff`); sections 11 and 12 are new.

## 2. Built-in checks

- A run of k steps equals step k of a longer run (constant lr, same stream), so the shorter grid points were read
  as checkpoints of the longest run. Bit-exact parameters and equal val accuracy and loss in 4/4 cases (planted
  lora-u 4000 vs 8000; digits10 lora-gboth lr 0.03 and lr 0.1 (diverged, NaN at the same place); global
  small-dense 2000 vs 4000).
- The reference base nets equal E6c's `full` rows (test and val): 30/30, and 30/30 again in the rerun.
- Greedy truncation at E6d's rho = 0.05 and 0.1 budgets reproduces E6d's `kfac-greedy` rows (ranks, val, test):
  60/60, and 60/60 in the rerun.
- small-dense against group E7b (`results/e7b_small.jsonl`, code d706696faa3d1964): 162/162 tuning evaluations
  have the same val and width, and 60/60 final runs have the same picked recipe, width, val and test.
- Repair checks (section 11.2 of the log):
  - On digits10 at beta 0.1 the fill rule adds nothing (16 values left), so lora-ufill must equal lora-u and
    lora-ginit-fill must equal lora-ginit. Tuning evaluations identical (val, val loss, ranks): 24/24 and 24/24.
    Finals identical test: 10/10 and 10/10.
  - The extended-grid runs reproduce, at the pre-registered grid points, the primary tuning rows of lora-u,
    lora-galloc and lora-gboth (48/48 each) and the control-arm tuning rows (48/48 each). Their pick on the
    pre-registered grid equals the pick used for the finals in 10/10 cases.
  - Cross-check with the reviewer's own runs: lora-ufill finals on planted and global at beta 0.1 have identical
    test to `verify/E7c_r1/conf_budget.jsonl` (20/20); the fresh-seed rows of lora-u, lora-gboth and lora-ufill
    have identical test to `verify/E7c_r1/conf_extra.jsonl` (80/80).

## 3. Pre-registered hypotheses

### HC1 (primary, beta = 0.1): lora-gboth - lora-u

| task | lora-u | lora-gboth | d | mark |
|---|---|---|---|---|
| digits10 | 0.936 | 0.949 | +1.2 [+0.4, +2.1] 8/10 | **WORKS** |
| planted | 0.877 | 0.889 | +1.1 [+0.1, +2.1] 7/10 | **WORKS** |
| global | 0.822 | 0.847 | +2.5 [+1.5, +3.6] 10/10 | **WORKS** |

Caveat on planted and global: the uniform rule spends only 1,173 of 1,674 values there, while the greedy ranks of
lora-gboth spend 1,597-1,641. Section 10 separates the two parts with a control arm (`lora-ufill`) that spends
1,641 values with random directions and no gradient information:
- On global, lora-ufill - lora-u is +3.7 [+3.0, +4.4] 10/10 WORKS, more than HC1's +2.5. lora-gboth - lora-ufill
  is -1.2 [-2.0, -0.4] 2/10 FAILS. Budget use explains all of the global HC1 gain.
- On planted, lora-ufill - lora-u is +0.8 [+0.1, +1.3] 8/10 WORKS. The rest, lora-gboth - lora-ufill, is
  +0.4 [-0.7, +1.3] 8/10 UNCLEAR.
- On digits10 lora-gboth stores fewer values than lora-u (1,940-1,960 vs 1,994) and still wins.

HC1 itself is defined as lora-gboth - lora-u, so its verdict words stay WORKS on all three tasks.

### HC2 (beta = 0.1): best gradient-chosen arm - small-dense

Val picks among arms 3-6 (mean tuning val): digits10 lora-galloc 0.9452 (lora-gboth 0.9396, lora-ginit 0.9369,
warm-proj 0.1049); planted lora-ginit 0.8920 (lora-gboth 0.8888, lora-galloc 0.8879, warm-proj 0.8821);
global warm-proj 0.9126 (lora-galloc 0.8602, lora-gboth 0.8573, lora-ginit 0.8476).

| task | picked arm | its test | small-dense test | d | mark |
|---|---|---|---|---|---|
| digits10 | lora-galloc | 0.939 | 0.949 | -1.1 [-2.0, -0.1] 3/10 | FAILS |
| planted | lora-ginit | 0.868 | 0.900 | -3.3 [-4.7, -1.7] 1/10 | FAILS |
| global | warm-proj | 0.919 | 0.912 | +0.7 [+0.3, +1.1] 8/10 | WORKS |

The SPEC says that if HC2 WORKS anywhere, that setting is the one worth a GPU plan (owner's approval needed). By
that pre-stated rule, warm-proj on global at beta 0.1 is that setting. The points below are exploratory. They argue
for caution, but caution departs from the SPEC's pre-stated consequence, and the decision is the owner's:
- On fresh seeds 10-19 (section 7) the same pair gives +0.6 [-0.1, +1.3] 7/10, UNCLEAR.
- The picked recipe (lr 0.03 / 4000 steps) sits next to divergence. The same lr with 8,000 steps diverged in 2 of
  3 tuning seeds (val 0.508 and 0.495). Over all warm-proj tuning runs on global (both betas, both step counts),
  lr 0.03 diverged in 3/12 and lr 0.1 in 7/12. No final at the picked recipe diverged (0/20, seeds 0-19).
- The win depends on the factor split. The balanced split of the same truncation (`warm-proj-bal`,
  exploratory) gives 0.905, 0.6 points below small-dense (-0.6 [-0.8, -0.4] 1/10).
- warm-proj stores 321 biases against small-dense's 91. Against a small-dense of width 19 whose weights plus
  biases match the LoRA arms' maximum (exploratory `small-dense-tot`, 0.904) the gap is +1.5 [+1.0, +2.1] 10/10.
- The small-dense pick sat at a corner of its grid (lowest lr 0.01, most steps 8000). An extended grid
  (lr down to 0.003, steps up to 16,000) picked the same recipe again (exploratory `small-dense-ext`).
- warm-proj runs 400 steps of the full 5 x 64 net, and every LoRA arm computes with the full 64-wide matrices
  (section 5). It is small to store, not small to run.

### HC3 (beta = 0.1): warm-proj - lora-u

| task | lora-u | warm-proj | d | mark |
|---|---|---|---|---|
| digits10 | 0.936 | 0.180 | -75.6 [-84.9, -58.0] 1/10 | FAILS |
| planted | 0.877 | 0.886 | +0.9 [-0.0, +1.7] 8/10 | UNCLEAR |
| global | 0.822 | 0.919 | +9.7 [+8.9, +10.3] 10/10 | WORKS |

On digits10, warm-proj with the factor split from the task instructions (the SPEC does not fix the split) diverges
(NaN) in 9 of 10 final seeds (seed 9 reaches 0.944). It diverged at every lr in tuning too, including 0.003. This
split makes U much larger than V. Over all 6 digits10 tuning runs at beta 0.1 and lr 0.003, the Frobenius norms
are |U_l| 6.2-61.1 and |V_l| 0.042-0.347, and the ratio |U_l| / |V_l| is 20 to 1,469 (in the first run alone it is
20 to 187). Hypothesis, supported by the exploratory balanced arm (section 7) but not proven: the large U makes
the gradient on V = U^T (dL/dW) large, so SGD steps on V blow up. With the balanced split (same product U V,
same stored values) digits10 trains normally (0.934).

## 4. Secondary (pre-registered as secondary)

### Mean test accuracy, final seeds 0-9

| arm | digits10 b0.05 | planted b0.05 | global b0.05 | digits10 b0.1 | planted b0.1 | global b0.1 |
|---|---|---|---|---|---|---|
| small-dense | 0.932 | 0.902 | 0.921 | 0.949 | 0.900 | 0.912 |
| lora-u | 0.827 | 0.876 | 0.800 | 0.936 | 0.877 | 0.822 |
| lora-u-beta | 0.814 | 0.791 | 0.816 | 0.822 | 0.834 | 0.838 |
| lora-galloc | 0.922 | 0.881 | 0.810 | 0.939 | 0.885 | 0.859 |
| lora-ginit | 0.830 | 0.865 | 0.800 | 0.946 | 0.868 | 0.831 |
| lora-gboth | 0.925 | 0.870 | 0.818 | 0.949 | 0.889 | 0.847 |
| warm-proj | 0.245 | 0.873 | 0.828 | 0.180 | 0.886 | 0.919 |
| reference: post-hoc seed+kfac-dW | 0.408 | 0.591 | 0.660 | 0.640 | 0.817 | 0.878 |
| full 5 x 64 (E6a recipe, not compressed) | 0.963 | 0.882 | 0.887 | 0.963 | 0.882 | 0.887 |

`figures/e7c_test_acc.png` shows these with 95% bootstrap CIs of the mean (data in `figures/e7c_test_acc.csv`).

### HC1-HC3 at beta = 0.05

| test | digits10 | planted | global |
|---|---|---|---|
| lora-gboth - lora-u | WORKS +9.8 [+0.9, +26.7] 9/10 | UNCLEAR -0.7 [-1.8, +0.6] 4/10 | WORKS +1.8 [+0.4, +3.4] 8/10 |
| best gradient arm - small-dense (picks: lora-ginit, lora-galloc, warm-proj) | FAILS -10.2 [-27.0, -1.5] 0/10 | FAILS -2.1 [-3.2, -0.9] 1/10 | FAILS -9.3 [-10.2, -8.5] 0/10 |
| warm-proj - lora-u | FAILS -58.2 [-80.9, -34.6] 0/10 | FAILS -0.4 [-1.1, +0.3] 4/10 | WORKS +2.8 [+1.2, +4.3] 9/10 |

The wide digits10 intervals come from single diverged seeds: lora-u seed 6 and lora-ginit seed 5 diverged
(NaN) at their picked lr 0.03. The digits10 WORKS does not rest only on lora-u seed 6: without it,
lora-gboth - lora-u is +1.5 [+0.6, +2.3] 8/9.

The budget confound applies here too. At beta 0.05 lora-u spends 714 of 990 values (72%) on digits10 and 661 of 828
(80%) on planted and global, while lora-galloc and lora-gboth spend 970-990 and 789. The control arm of section 10
matches or beats lora-gboth in every beta 0.05 cell (lora-gboth - lora-ufill: -0.3 UNCLEAR, -0.2 UNCLEAR,
-2.0 FAILS).

### lora-u-beta - lora-u, and arms 3 and 4 alone

| test | beta | digits10 | planted | global |
|---|---|---|---|---|
| lora-u-beta - lora-u | 0.05 | UNCLEAR -1.3 [-25.2, +23.3] 1/10 | FAILS -8.5 [-19.4, -0.7] 2/10 | WORKS +1.6 [+0.9, +2.1] 9/10 |
| | 0.1 | FAILS -11.4 [-27.7, -2.9] 0/10 | FAILS -4.4 [-12.5, +0.2] 3/10 | WORKS +1.6 [+0.7, +2.4] 9/10 |
| lora-galloc - lora-u (ranks only) | 0.05 | WORKS +9.5 [+0.8, +26.4] 9/10 | UNCLEAR +0.5 [-0.6, +1.8] 4/10 | UNCLEAR +1.0 [-0.4, +2.3] 7/10 |
| | 0.1 | UNCLEAR +0.2 [-0.3, +1.1] 4/10 | WORKS +0.8 [+0.4, +1.3] 7/10 | WORKS +3.7 [+3.0, +4.4] 10/10 |
| lora-ginit - lora-u (directions only) | 0.05 | UNCLEAR +0.3 [-24.2, +25.2] 5/10 | FAILS -1.2 [-2.4, +0.2] 2/10 | UNCLEAR +0.0 [-1.0, +1.0] 4/10 |
| | 0.1 | WORKS +0.9 [+0.4, +1.6] 7/10 | FAILS -1.0 [-2.3, +0.4] 3/10 | UNCLEAR +0.9 [-0.3, +2.0] 7/10 |

At beta 0.1, on digits10 the HC1 gain comes with the gradient directions on seeds 0-9 (lora-ginit WORKS,
lora-galloc UNCLEAR); lora-u already spends 99% of the budget there. On planted and global, "lora-galloc - lora-u"
mixes two things: where the rank goes, and how much of the budget is spent (lora-u spends 70%). The control arm of
section 10 separates them. An arm with random directions and ranks [2, 3, 3, 3, 2, 1] (1,641 values, no gradient
information) gains the same over lora-u as lora-galloc (+0.8 on planted and +3.7 on global). lora-galloc minus
that arm is +0.1 and -0.1 (UNCLEAR). So on planted and global the gain of arm 3 comes with using more of the
budget, not with the gradient ranks.

The per-layer scalar of lora-u-beta collapses some runs to a constant output: 5 final runs (digits10 seed 0 at both
betas, planted seeds 2 and 9 at beta 0.05 and seed 8 at beta 0.1), with a finite loss of ln 10 or ln 2.

### Ranks (mean over final seeds, input layer first, output layer last)

| task, beta | lora-u | lora-galloc / gboth | warm-proj | reference (post-hoc) |
|---|---|---|---|---|
| digits10, 0.1 | [3, 3, 3, 3, 3, 1] | [3.1, 3.0, 2.5, 2.2, 2.5, 3.4] | [2.9, 2.7, 2.2, 2.4, 2.8, 4.0] | [3.3, 2.8, 2.5, 2.2, 2.2, 4.0] |
| planted, 0.1 | [1, 2, 2, 2, 2, 1] | [2.8, 3.4, 2.9, 2.1, 1.8, 1.0] | [4.8, 4.0, 2.6, 1.5, 1.0, 1.0] | [5.7, 4.1, 1.8, 1.5, 1.0, 1.0] |
| global, 0.1 | [1, 2, 2, 2, 2, 1] | [2.0, 3.6, 2.8, 2.6, 2.0, 1.0] | [5.0, 4.9, 2.0, 1.1, 1.0, 1.0] | [5.0, 4.6, 1.1, 2.0, 1.3, 1.0] |
| digits10, 0.05 | [1, 1, 1, 1, 1, 1] | [1.5, 1.4, 1.4, 1.1, 1.1, 2.0] | [1.5, 1.1, 1.1, 1.1, 1.2, 3.0] | [1.9, 1.2, 1.0, 1.0, 1.0, 2.8] |
| planted, 0.05 | [1, 1, 1, 1, 1, 1] | [1.0, 1.9, 1.0, 1.1, 1.0, 1.0] | [1.9, 1.1, 1.0, 1.0, 1.0, 1.0] | [2.0, 1.0, 1.0, 1.0, 1.0, 1.0] |
| global, 0.05 | [1, 1, 1, 1, 1, 1] | [1.0, 1.3, 1.4, 1.3, 1.0, 1.0] | [1.9, 1.1, 1.0, 1.0, 1.0, 1.0] | [2.0, 1.0, 1.0, 1.0, 1.0, 1.0] |

Observed: the warm-up delta puts its rank into the first layers, close to where the trained net's delta puts it
(reference); the start gradient spreads the rank more evenly over the hidden layers. Every digits10 allocator
gives the 10 x 64 output layer more rank than the uniform rule.

### Other secondary comparisons
- lora-u - small-dense: FAILS in all 6 cells (beta 0.05: -10.5, -2.6, -12.1; beta 0.1: -1.3, -2.3, -8.9 for
  digits10, planted, global).
- The post-hoc reference loses to small-dense in all 6 cells (beta 0.1: -30.9, -8.4, -3.4) and to lora-u in 5
  of 6 (it beats lora-u on global at beta 0.1, +5.6 [+4.7, +6.5]). It costs no extra training of its own but
  needs the full 5 x 64 net to be trained first.
- Every gradient-chosen arm separately against small-dense (no pick; `logs/e7c_analyze.log` section 7): FAILS in
  every cell except warm-proj on global at beta 0.1 (WORKS, as in HC2) and lora-gboth on digits10 at beta 0.1
  (UNCLEAR, -0.1 [-0.9, +0.7] 4/10).

## 5. Costs

| task, beta | small-dense: width, weight values, biases | LoRA arms: weight values (range over arms and seeds), biases | dense 5 x 64 weight values |
|---|---|---|---|
| digits10, 0.05 | 9, 990, 55 | 714-990, 330 | 21,120 |
| digits10, 0.1 | 15, 2,010, 85 | 1,940-2,000, 330 | 21,120 |
| planted / global, 0.05 | 12, 828, 61 | 661-789, 321 | 17,728 |
| planted / global, 0.1 | 18, 1,674, 91 | 1,173-1,641, 321 | 17,728 |

- Control arms of the repair (section 10), weight values: 970 and 1,994 (digits10, beta 0.05 and 0.1); 745 and
  1,641 (planted and global). Biases as the other LoRA arms.
- Bytes: 4 bytes per fp32 value. The LoRA arms add 8 bytes for the seed of W0. lora-u-beta adds its 6 scalars,
  counted in its values (720, 667, 2,000, 1,179).
- The seed's 8 bytes are not counted in the budget. At digits10 beta 0.05 some arms store exactly the 990-value
  budget: warm-proj in 10/10 final seeds, lora-galloc and lora-gboth in 5/10, the reference in 9/10 (and the
  exploratory warm-proj-bal 10/10, lora-gboth-nat 1/10). With the seed that is 3,968 bytes against small-dense's
  3,960 weight bytes (+0.2%). This favours the LoRA arms, which lose that comparison anyway; no verdict changes.
- Compute per example of a forward pass, in multiply-adds: small-dense 828-2,010; every LoRA arm uses the full
  64-wide matrices W0 + U V, i.e. 17,728 (planted, global) or 21,120 (digits10), about 10-21 times more.
- Steps: picked steps per arm are in `logs/e7c_analyze.log` section 4 (4,000 or 8,000 for the LoRA arms;
  2,000-8,000 for small-dense). warm-proj's total includes 10% dense 5 x 64 steps (400 or 800). Arms 3-5 add
  50 forward and backward passes at W0 for the start statistics.
- Wall time (shared machine, not a controlled timing): mean final run 2.4-3.7 s for the LoRA-type arms (primary
  and exploratory, warm-proj included); 2.3 s for small-dense, 2.9 s for small-dense-ext and 2.2 s for
  small-dense-tot. All tuning runs together took 1.0 h of single-thread time; the whole E7c group took about
  1.3 hours of wall-clock time. The repair added 0.28 h of tuning and 0.22 h of final runs (single-thread sums),
  about 16 minutes of wall-clock time.

## 6. Divergences and failures (counted)

- Tuning runs (end of run) with a non-finite val loss or a failed warm-up, over tasks, betas and tuning seeds:
  small-dense 0/54; lora-u lr 0.1 8/18; lora-u-beta lr 0.1 15/18; lora-galloc lr 0.1 10/18; lora-ginit lr 0.03
  1/18, lr 0.1 11/18; lora-gboth lr 0.1 14/18; warm-proj lr 0.003 12/36, lr 0.01 18/36, lr 0.03 27/36,
  lr 0.1 22/36. None of arms 1-5 diverged at lr 0.003 or 0.01.
- 16 tuning runs carry an `error` field (8 warm-proj, 8 warm-proj-bal): the dense warm-up at lr 0.1 diverged
  for seed 102 on digits10 and planted (warm-ups of 400 and 800 steps; the same warm-ups recur at both betas).
  They count as val 0 in the pick mean.
- Final runs: 19 of 660 diverged (17 warm-proj on digits10, 1 lora-u, 1 lora-ginit, both digits10 beta 0.05).
  5 lora-u-beta finals collapsed to a constant output with a finite loss (section 4). All are kept in the
  means with their measured accuracy.
- Repair runs: control-arm tuning runs diverged only at lr 0.1 (lora-ufill 11/18, lora-ginit-fill 15/18); 47 of
  288 tuning evaluations in all. Extended-grid tuning: 28 of 420 evaluations diverged. Finals: 0 of 120 control-arm
  finals, 0 of 180 fresh-seed runs and 0 extended-grid finals diverged. No repair row has an `error` field.

## 7. Exploratory (not pre-registered)

**Added after a smoke test on tuning seed 100, before any final run:**
- `warm-proj-bal`: as warm-proj, but each component is rescaled so |u_k| = |v_k| (same U V product, same values).
- `lora-gboth-nat`: as lora-gboth, but the start gradient is whitened as a gradient, N = B^-1 G_l A^-1, instead
  of B G_l A. Under the K-FAC model the first-order loss change of an update X is <G, X>, and with Y = B X A this
  is <B^-1 G A^-1, Y>; so N, not B G A, is the gradient in the whitened coordinates. V rows = q_k^T A^-1 of N.

No record of that smoke test was kept (no JSONL row and no log). The code timing supports "before any final run":
the `e7c_run.py` version with both arms (code 85572ac237c840ea) wrote every final row. That the smoke test read
val only cannot be shown from the records.

| test | beta | digits10 | planted | global |
|---|---|---|---|---|
| warm-proj-bal - warm-proj | 0.05 | WORKS +66.7 [+44.3, +82.2] 10/10 | UNCLEAR +0.6 [-0.4, +1.6] 7/10 | WORKS +1.2 [+0.3, +2.3] 7/10 |
| | 0.1 | WORKS +75.4 [+57.5, +84.9] 9/10 | WORKS +0.7 [+0.2, +1.3] 7/10 | FAILS -1.3 [-1.6, -1.0] 0/10 |
| warm-proj-bal - lora-u | 0.05 | UNCLEAR +8.5 [-0.6, +25.6] 6/10 | UNCLEAR +0.3 [-0.8, +1.3] 6/10 | WORKS +4.0 [+2.6, +5.9] 10/10 |
| | 0.1 | UNCLEAR -0.2 [-1.0, +0.6] 5/10 | WORKS +1.6 [+1.0, +2.2] 10/10 | WORKS +8.3 [+7.6, +8.9] 10/10 |
| warm-proj-bal - small-dense | 0.05 | FAILS -2.0 [-2.9, -1.0] 2/10 | FAILS -2.3 [-3.5, -1.0] 1/10 | FAILS -8.1 [-9.2, -7.1] 0/10 |
| | 0.1 | FAILS -1.5 [-2.6, -0.5] 1/10 | FAILS -0.7 [-1.6, +0.3] 3/10 | FAILS -0.6 [-0.8, -0.4] 1/10 |
| lora-gboth-nat - lora-gboth | 0.05 | FAILS -0.9 [-1.7, -0.1] 3/10 | WORKS +0.9 [+0.1, +1.8] 6/10 | FAILS -1.5 [-3.5, +0.4] 4/10 |
| | 0.1 | FAILS -2.4 [-3.4, -1.3] 1/10 | UNCLEAR -0.2 [-1.2, +0.7] 4/10 | WORKS +3.0 [+2.0, +4.1] 10/10 |
| lora-gboth-nat - lora-u | 0.1 | FAILS -1.1 [-2.1, +0.1] 2/10 | UNCLEAR +0.9 [-0.0, +1.8] 8/10 | WORKS +5.5 [+4.0, +7.0] 10/10 |

Mean test: warm-proj-bal 0.912, 0.879, 0.840 (beta 0.05) and 0.934, 0.893, 0.905 (beta 0.1); lora-gboth-nat
0.916, 0.879, 0.804 and 0.925, 0.886, 0.877 (digits10, planted, global). The balanced split removes the digits10
collapse, but it is 1.3 points worse than the instruction-given split on global at beta 0.1. Neither whitening of
the start gradient is better on every task. With these two arms added to the HC2 pick, the picks become
warm-proj-bal / lora-galloc / warm-proj-bal (beta 0.05) and lora-galloc / warm-proj-bal / warm-proj (beta 0.1),
and the verdicts against small-dense are unchanged (FAILS in 5 cells, WORKS on global at beta 0.1).

**Added after the primary finals had been read (so these were chosen with test results in view; they only check
the comparator of HC2):**
- `small-dense-ext` (`e7c_sdext.py`): the small-dense net with lr {0.003, 0.01, 0.03, 0.1} x steps
  {2000, 4000, 8000, 16000}. It picked the same recipe as small-dense in 3 of 6 cells (digits10 at both betas,
  global at beta 0.1). On global at beta 0.05 it picked 16,000 steps at the same lr (+0.1 [-0.1, +0.3]). On
  planted it picked lr 0.003 / 16,000 steps (again a grid corner) and scored higher: +1.4 [+0.2, +2.8]
  (beta 0.05) and +1.3 [+0.3, +2.4] (beta 0.1). So the pre-registered small-dense was under-tuned on planted, which only
  widens the HC2 FAILS there (HC2-picked arm - small-dense-ext: -4.6 [-6.4, -2.9] at beta 0.1).
- `small-dense-tot`: width chosen so that weights + biases <= budget + the LoRA arms' 321-330 biases (width 10,
  14, 14 at beta 0.05; 16, 19, 19 at beta 0.1), same extended grid. Test 0.932, 0.918, 0.921 and 0.948, 0.911,
  0.904. HC2-picked arm - small-dense-tot at beta 0.1: -0.9 [-1.5, -0.2], -4.3 [-6.1, -2.8], +1.5 [+1.0, +2.1].
  lora-gboth - small-dense-tot at beta 0.1: +0.1 [-0.5, +0.8] (UNCLEAR), -2.2, -5.6.
- Fresh seeds (`e7c_fresh.py`): the only HC2 WORKS cell (global, beta 0.1, warm-proj vs small-dense) on seeds
  10-19 with the picked recipes: warm-proj 0.918, small-dense 0.912, d = +0.6 [-0.1, +1.3] 7/10, UNCLEAR; no
  divergence.

**Added after review round 1** (section 10): the control arms `lora-ufill` and `lora-ginit-fill`, HC1 and its
parts on fresh seeds 10-19, and an extended grid for the LoRA arms on planted and global.

## 8. Deviations from the SPEC, with reasons

1. Start statistics come from a separate stream `Batches(n, 64, 3000 + s)`, not from "the first 50 minibatches of
   the training stream". Reason: the task instructions asked for this; it keeps the training batches the same
   for every arm. The statistics still use training data only.
2. The SPEC says the beta 0.1 budget equals E6f's. It does not: E6f's budget was E6a's uniform rho = 0.1 budget
   (3,914 and 3,304 values, about 18.5% of the dense weights). Following E7b's small-dense rule, as the task
   instructions say, beta 0.1 here means 2,010 and 1,674 values (9.5% and 9.4%), about half of E6f's budget.
   (I count 21,120 dense weight values on digits10; RESULT_E6 states 20,992.)
3. small-dense uses E7b's grid (lr {0.01, 0.03, 0.1} x steps {2000, 4000, 8000}), not the LoRA grid. Reason:
   the SPEC defines arm 7 as E7b's arm 14, and the task instructions name E7b's grid. The review checked this: on
   the LoRA grid small-dense picks the same recipe in 5 of 6 cells; on digits10 at beta 0.1 it would pick
   lr 0.03 / 4000, and HC2 there is still FAILS, -1.1 [-2.0, -0.1] 2/10 (`verify/E7c_r1/conf_extra.jsonl`; a
   reviewer number, not rerun by me).
4. warm-proj details the SPEC leaves open were fixed as follows: the factor split from the task instructions
   (U = B^-1 P_r Sigma_r^1/2, V = Sigma_r^1/2 Q_r^T A^-1); warm-up length round(0.1 x steps) = 400 or 800, counted
   in the total steps; warm-up biases kept; momentum restarted at the switch; the training stream continued. A
   diverged warm-up is recorded as an error row and counts as val 0 in the pick.
5. The shorter grid points of the LoRA arms and small-dense were read as checkpoints of the longest run (verified
   bit-exact, section 2). warm-proj runs are separate for each steps value because the warm-up length differs.
6. He-uniform V uses its own generator seeded 50,000 + s; the SPEC fixes only the distribution.
7. The exploratory arms and checks in sections 7 and 10 are not in the SPEC. They do not change any pre-registered
   verdict.
8. The extended grid of the repair caps lr 0.1 at 8,000 steps. Reason: lr 0.1 diverged in most 8,000-step LoRA
   tuning runs, and the same grid as the review's lets the two be compared.

## 9. What I could not do, and what was cut

- Nothing from the primary or the pre-registered secondary items was cut. Nothing was cut in the repair.
- The budget question of HC1 was separated in the repair (section 10). Still open: the review's over-budget arm
  `lora-ufill3` (uniform rank 3 on the hidden layers, 1,685 values, 11 over budget) was not rerun, because it
  breaks the budget rule. Its numbers are in the review (`verify/E7c_r1/REVIEW.md`, section 3).
- No GPU-scale or larger-task check. By the SPEC's rule, the one HC2 WORKS (global, beta 0.1, warm-proj) is the
  setting worth a GPU plan. The exploratory caveats in section 3 (UNCLEAR on fresh seeds, a recipe next to
  divergence, dependence on the factor split) argue for caution. That caution is my judgment, not a SPEC rule; the
  owner decides, and any GPU run needs the owner's approval.
- An independent review was run: `verify/E7c_r1/REVIEW.md`. Section 10 answers it.

## 10. Repair after review round 1

### 10.1 What the review found, and what changed

| issue (REVIEW.md) | confirmed? | what changed |
|---|---|---|
| **B1 (blocking)**: on planted and global the HC1 gain comes from spending more of the budget, not from the gradient ranks | Yes. My own control arms reproduce the reviewer's numbers bit for bit (20/20 finals, 80/80 fresh rows) | New script `e7c_fill.py` with two control arms and three runs (10.2-10.4); new analysis sections 11-12; sentence after the "arms 3 and 4" table, HC1 caveat, key findings and section 9 rewritten |
| 1: HC1 on digits10 did not replicate on fresh seeds | Yes: +0.6 [-0.2, +1.3] 6/10 UNCLEAR (10.3) | Key finding 5 says so |
| 2: the HC2 WORKS recipe sits next to divergence | Yes: 2/3 at 8,000 steps; 3/12 at lr 0.03 and 7/12 at lr 0.1 on global; 0/20 finals | Added to HC2 (section 3) |
| 3: "does not yet justify a GPU plan" departs from the SPEC's rule | Yes | HC2 and section 9 now state the SPEC's rule, label the caution as my judgment, and leave the call to the owner |
| 4: the seed's 8 bytes are not in the budget | Yes: 3,968 vs 3,960 bytes at digits10 beta 0.05 | Numbers added to section 5 |
| 5: the budget confound also applies at beta 0.05 | Yes; the control matches or beats lora-gboth in all three beta 0.05 cells | Paragraph added after the beta 0.05 table; digits10 WORKS without seed 6: +1.5 [+0.6, +2.3] 8/9 |
| 6: factor-norm wording | Yes: ratio up to 1,469 over all 6 runs | HC3 text corrected. The `e7c_run.py` docstring (norm of U about 100-300, norm of V about 0.02) is also wrong; it was left unchanged so that code identity 85572ac237c840ea still matches the records |
| 7: "warm-proj as specified" overstates the SPEC | Yes | Reworded everywhere to "the factor split from the task instructions (the SPEC does not fix it)" |
| 8: the smoke test left no record | Yes | Stated in section 7 |
| 9: section 9 said no review was run | Yes | Section 9 points to the review |
| 10: the 2.2 s lower end of the wall time is small-dense-tot | Yes | Section 5 gives 2.4-3.7 s for the LoRA-type arms and the small-dense arms separately |
| 11: extended-grid robustness | Yes (10.4) | Reported in 10.4 |

The blocking issue was about a conclusion, not about a record. No JSONL row was wrong, so none was moved to
`results/superseded/` and no existing run had to be rerun. The fix is new code (`e7c_fill.py`), new runs and new
analysis sections. The round-0 analysis output is kept as `logs/superseded/e7c_analyze_r0.log`.

### 10.2 Control arms and the split of HC1 (exploratory, seeds 0-9)

`lora-ufill`: fill ranks, random He-uniform V (generator 50,000 + s), U = 0. It uses no gradient information.
`lora-ginit-fill`: fill ranks, lora-ginit's gradient directions, U = 0. The fill rule was fixed in the
`e7c_fill.py` docstring before its first run. Both were tuned on the pre-registered LoRA grid with tuning seeds
100-102 (val only), then run on final seeds 0-9 (test read once per arm and seed).

| task, beta | fill ranks | values (share of budget) | lora-u values | lora-galloc / gboth values |
|---|---|---|---|---|
| digits10, 0.1 | [3, 3, 3, 3, 3, 1] | 1,994 (99%) | 1,994 (99%) | 1,940-1,960 |
| planted / global, 0.1 | [2, 3, 3, 3, 2, 1] | 1,641 (98%) | 1,173 (70%) | 1,597-1,641 (planted), 1,641 (global) |
| digits10, 0.05 | [2, 2, 1, 1, 1, 1] | 970 (98%) | 714 (72%) | 970-990 |
| planted / global, 0.05 | [2, 1, 1, 1, 1, 1] | 745 (90%) | 661 (80%) | 789 |

At beta 0.1 the control stores at least as many values as lora-galloc in every seed (10/10 on each task), which
favours the control slightly. At beta 0.05 on planted and global it stores fewer (745 vs 789). On digits10 at
beta 0.1 nothing fits in the 16 values left, so the control arms equal lora-u and lora-ginit exactly (section 2).

Picks (lr / steps, mean tuning val), beta 0.1: lora-ufill digits10 0.03 / 4000 (0.9350), planted 0.01 / 8000
(0.8868), global 0.03 / 8000 (0.8626); lora-ginit-fill digits10 0.03 / 4000 (0.9369), planted 0.003 / 8000
(0.8829, lr edge), global 0.01 / 4000 (0.8623). The beta 0.05 picks are in log section 11.3.

Mean test, final seeds 0-9:

| task, beta | lora-u | lora-galloc | lora-ginit | lora-gboth | lora-ufill | lora-ginit-fill |
|---|---|---|---|---|---|---|
| digits10, 0.1 | 0.936 | 0.939 | 0.946 | 0.949 | 0.936 | 0.946 |
| planted, 0.1 | 0.877 | 0.885 | 0.868 | 0.889 | 0.885 | 0.886 |
| global, 0.1 | 0.822 | 0.859 | 0.831 | 0.847 | 0.860 | 0.844 |
| digits10, 0.05 | 0.827 | 0.922 | 0.830 | 0.925 | 0.928 | 0.925 |
| planted, 0.05 | 0.876 | 0.881 | 0.865 | 0.870 | 0.872 | 0.873 |
| global, 0.05 | 0.800 | 0.810 | 0.800 | 0.818 | 0.838 | 0.843 |

Split of HC1 at beta 0.1 (paired over seeds 0-9, test points; marks applied descriptively, not pre-registered):

| difference | what it isolates | digits10 | planted | global |
|---|---|---|---|---|
| lora-gboth - lora-u | HC1 (as in section 3) | +1.2 [+0.4, +2.1] 8/10 WORKS | +1.1 [+0.1, +2.1] 7/10 WORKS | +2.5 [+1.5, +3.6] 10/10 WORKS |
| lora-ufill - lora-u | budget spend only (random V) | 0 (identical arms) | +0.8 [+0.1, +1.3] 8/10 WORKS | +3.7 [+3.0, +4.4] 10/10 WORKS |
| lora-galloc - lora-ufill | gradient ranks at about equal spend (random V) | +0.2 [-0.3, +1.1] 4/10 UNCLEAR | +0.1 [-0.6, +0.8] 5/10 UNCLEAR | -0.1 [-0.7, +0.5] 6/10 UNCLEAR |
| lora-gboth - lora-ginit-fill | gradient ranks at about equal spend (gradient V) | +0.3 [-0.3, +1.0] 5/10 UNCLEAR | +0.2 [-0.6, +1.1] 6/10 UNCLEAR | +0.3 [-0.4, +1.0] 4/10 UNCLEAR |
| lora-ginit-fill - lora-ufill | gradient directions at equal spend (fill ranks) | +0.9 [+0.4, +1.6] 7/10 WORKS | +0.1 [-0.5, +0.8] 6/10 UNCLEAR | -1.5 [-2.5, -0.6] 1/10 FAILS |
| lora-gboth - lora-galloc | gradient directions given gradient ranks | +1.0 [+0.3, +1.7] 7/10 WORKS | +0.3 [-0.9, +1.4] 6/10 UNCLEAR | -1.2 [-1.9, -0.5] 3/10 FAILS |
| lora-gboth - lora-ufill | all gradient information at about equal spend | +1.2 [+0.4, +2.1] 8/10 WORKS | +0.4 [-0.7, +1.3] 8/10 UNCLEAR | -1.2 [-2.0, -0.4] 2/10 FAILS |

What this shows, at beta 0.1 on seeds 0-9:
- Global: spending the budget gives +3.7 with no gradient information. The gradient ranks add -0.1 at equal spend.
  The gradient directions cost -1.5 (FAILS). Budget use explains all of the HC1 gain.
- Planted: spending the budget gives +0.8 of HC1's +1.1. The rest (+0.4) is UNCLEAR, and neither the ranks
  (+0.1, +0.2) nor the directions (+0.1, +0.3) alone are distinguishable from 0.
- Digits10: lora-u already spends 99% of the budget. The gain comes with the gradient directions (+0.9 alone,
  +1.0 given gradient ranks, both WORKS); the gradient ranks add +0.2 to +0.3 (UNCLEAR).
- "Comes with the gradient ranks" (the round-0 wording for planted and global) is not supported on any task.

The same split at beta 0.05 (secondary cells; seeds 0-9):

| difference | digits10 | planted | global |
|---|---|---|---|
| lora-gboth - lora-u | +9.8 [+0.9, +26.7] 9/10 WORKS | -0.7 [-1.8, +0.6] 4/10 UNCLEAR | +1.8 [+0.4, +3.4] 8/10 WORKS |
| lora-ufill - lora-u | +10.1 [+1.1, +26.7] 8/10 WORKS | -0.5 [-1.9, +1.0] 4/10 UNCLEAR | +3.8 [+2.0, +5.6] 9/10 WORKS |
| lora-galloc - lora-ufill | -0.6 [-1.6, +0.4] 5/10 FAILS | +1.0 [-0.1, +2.0] 6/10 UNCLEAR | -2.8 [-4.5, -1.1] 1/10 FAILS |
| lora-gboth - lora-ginit-fill | -0.0 [-1.1, +0.9] 6/10 UNCLEAR | -0.3 [-1.3, +0.7] 4/10 UNCLEAR | -2.5 [-3.2, -1.8] 0/10 FAILS |
| lora-ginit-fill - lora-ufill | -0.3 [-1.2, +0.7] 3/10 UNCLEAR | +0.1 [-1.1, +1.3] 6/10 UNCLEAR | +0.5 [-0.6, +1.7] 4/10 UNCLEAR |
| lora-gboth - lora-galloc | +0.3 [-0.3, +0.8] 6/10 UNCLEAR | -1.1 [-1.9, -0.4] 2/10 FAILS | +0.8 [-0.7, +2.3] 5/10 UNCLEAR |
| lora-gboth - lora-ufill | -0.3 [-1.4, +0.8] 5/10 UNCLEAR | -0.2 [-1.2, +0.7] 4/10 UNCLEAR | -2.0 [-3.3, -0.6] 2/10 FAILS |

At beta 0.05 the two secondary WORKS cells of lora-gboth - lora-u (digits10, global) are matched by the control
(+10.1 and +3.8). At equal spend, gradient information is UNCLEAR or FAILS in every beta 0.05 cell.

### 10.3 Fresh seeds 10-19 (exploratory, beta 0.1)

Seeds 10-19 played no part in any pick. Recipes are the val picks above. 180 runs, 0 diverged, 0 errors.
Mean test: digits10 lora-u 0.943, lora-galloc 0.937, lora-ginit 0.942, lora-gboth 0.949, lora-ufill 0.943,
lora-ginit-fill 0.942; planted 0.873, 0.893, 0.878, 0.896, 0.888, 0.895; global 0.828, 0.863, 0.828, 0.858, 0.865,
0.854 (same arm order).

| difference | what it isolates | digits10 | planted | global |
|---|---|---|---|---|
| lora-gboth - lora-u | HC1 | +0.6 [-0.2, +1.3] 6/10 UNCLEAR | +2.3 [+0.6, +4.3] 8/10 WORKS | +2.9 [+2.1, +3.8] 10/10 WORKS |
| lora-ufill - lora-u | budget spend only | 0 (identical arms) | +1.5 [-0.5, +3.9] 6/10 UNCLEAR | +3.7 [+2.5, +4.7] 9/10 WORKS |
| lora-galloc - lora-ufill | gradient ranks at about equal spend (random V) | -0.6 [-1.3, +0.0] 1/10 FAILS | +0.5 [-0.3, +1.3] 7/10 UNCLEAR | -0.2 [-1.1, +0.9] 3/10 UNCLEAR |
| lora-gboth - lora-ginit-fill | gradient ranks at about equal spend (gradient V) | +0.7 [-0.1, +1.5] 6/10 UNCLEAR | +0.1 [-0.3, +0.5] 7/10 UNCLEAR | +0.4 [-0.3, +1.2] 4/10 UNCLEAR |
| lora-ginit-fill - lora-ufill | gradient directions at equal spend | -0.1 [-0.9, +0.6] 5/10 UNCLEAR | +0.7 [-0.3, +1.7] 6/10 UNCLEAR | -1.1 [-1.9, -0.1] 1/10 FAILS |
| lora-gboth - lora-galloc | gradient directions given gradient ranks | +1.2 [+0.6, +2.0] 8/10 WORKS | +0.3 [-0.3, +1.0] 6/10 UNCLEAR | -0.6 [-1.2, +0.1] 3/10 FAILS |
| lora-gboth - lora-ufill | all gradient information at about equal spend | +0.6 [-0.2, +1.3] 6/10 UNCLEAR | +0.8 [-0.0, +1.6] 6/10 UNCLEAR | -0.7 [-1.3, -0.1] 2/10 FAILS |

On global the pattern repeats: the budget explains the gain, and gradient information at equal spend FAILS
(-0.7). On planted HC1 is larger than on seeds 0-9 (+2.3), and lora-gboth - lora-ufill is +0.8 with a CI lower
bound of -0.0, UNCLEAR. On digits10 HC1 is +0.6 UNCLEAR, and the directions alone (lora-ginit - lora-u, here equal
to lora-ginit-fill - lora-ufill) are -0.1, so the digits10 "gradient directions" result rests on seeds 0-9;
on seeds 10-19 only the directions given gradient ranks replicate (+1.2 WORKS).

### 10.4 Extended grid (exploratory, chosen after the results were known; planted and global, beta 0.1)

Grid lr {0.001, 0.003, 0.01, 0.03, 0.1} x steps {4000, 8000, 16000}, lr 0.1 only up to 8000, tuning seeds
100-102. Finals on seeds 0-9 were run only where the extended-grid pick differs from the pre-registered-grid pick.

| task | arm | pre-registered-grid pick: lr / steps, val, test | extended-grid pick: lr / steps, val, test |
|---|---|---|---|
| planted | lora-u | 0.03 / 8000, 0.8727, 0.877 | 0.03 / 16000, 0.8891, 0.872 |
| planted | lora-galloc | 0.01 / 4000, 0.8879, 0.885 | same |
| planted | lora-gboth | 0.003 / 8000, 0.8888, 0.889 | same |
| planted | lora-ufill | 0.01 / 8000, 0.8868, 0.885 | same |
| planted | lora-ginit-fill | 0.003 / 8000, 0.8829, 0.886 | 0.01 / 16000, 0.8891, 0.882 |
| global | lora-u | 0.03 / 4000, 0.8277, 0.822 | 0.03 / 16000, 0.8398, 0.828 |
| global | lora-galloc | 0.03 / 4000, 0.8602, 0.859 | 0.03 / 16000, 0.8631, 0.859 |
| global | lora-gboth | 0.01 / 4000, 0.8573, 0.847 | 0.03 / 16000, 0.8607, 0.869 |
| global | lora-ufill | 0.03 / 8000, 0.8626, 0.860 | same |
| global | lora-ginit-fill | 0.01 / 4000, 0.8623, 0.844 | 0.03 / 16000, 0.8719, 0.872 |

| difference (extended-grid picks) | what it isolates | planted | global |
|---|---|---|---|
| lora-gboth - lora-u | HC1 | +1.6 [+0.4, +2.8] 7/10 WORKS | +4.1 [+3.0, +5.2] 10/10 WORKS |
| lora-ufill - lora-u | budget spend only | +1.3 [+0.3, +2.1] 8/10 WORKS | +3.1 [+2.2, +4.0] 10/10 WORKS |
| lora-galloc - lora-ufill | gradient ranks at about equal spend (random V) | +0.1 [-0.6, +0.8] 5/10 UNCLEAR | -0.1 [-0.9, +0.8] 5/10 UNCLEAR |
| lora-gboth - lora-ginit-fill | gradient ranks at about equal spend (gradient V) | +0.6 [-0.7, +2.2] 4/10 UNCLEAR | -0.3 [-0.8, +0.2] 2/10 FAILS |
| lora-ginit-fill - lora-ufill | gradient directions at equal spend | -0.3 [-1.7, +1.0] 5/10 UNCLEAR | +1.3 [+0.8, +1.8] 10/10 WORKS |
| lora-gboth - lora-galloc | gradient directions given gradient ranks | +0.3 [-0.9, +1.4] 6/10 UNCLEAR | +1.0 [-0.0, +2.0] 8/10 UNCLEAR |
| lora-gboth - lora-ufill | all gradient information at about equal spend | +0.4 [-0.7, +1.3] 8/10 UNCLEAR | +1.0 [+0.2, +1.7] 8/10 WORKS |

- The gradient ranks add nothing at equal spend under either grid (-0.3 to +0.6, never WORKS).
- On global the gradient directions flip sign with the grid: -1.5 FAILS on the pre-registered grid, +1.3 WORKS
  on the extended grid, where the direction arms pick 16,000 steps. The val differences behind these picks are
  small (for lora-gboth on global, mean tuning val 0.8573 at lr 0.01 / 4000 and 0.8607 at lr 0.03 / 16000), while
  the test means differ by 2.2 points (0.847 vs 0.869). Hypothesis, not tested: the gradient-direction start
  needs longer training on global, and 3 tuning seeds are too few to pick its recipe reliably.
- This matches the review's fairness note (lora-gboth +1.0 over lora-ufill on global with the extended grid).
- Robustness of HC1 (review point 11): with extended-grid picks, lora-u on planted picks 16,000 steps (val
  0.8891 vs 0.8727) but its test drops (0.872 vs 0.877); HC1 on planted is then +1.6 [+0.4, +2.8] WORKS.
  lora-gboth's lr-edge pick on planted (lr 0.003 / 8000) stays the same when lr 0.001 and 16,000 steps are added.

### 10.5 Verdicts and conclusions before and after the repair

Every pre-registered verdict is computed from the same records as before, so none changes:

| item | before | after |
|---|---|---|
| HC1 digits10 / planted / global | WORKS / WORKS / WORKS | WORKS / WORKS / WORKS (unchanged) |
| HC2 digits10 / planted / global | FAILS / FAILS / WORKS | FAILS / FAILS / WORKS (unchanged) |
| HC3 digits10 / planted / global | FAILS / UNCLEAR / WORKS | FAILS / UNCLEAR / WORKS (unchanged) |
| beta 0.05: lora-gboth - lora-u | WORKS / UNCLEAR / WORKS | unchanged |
| beta 0.05: best gradient arm - small-dense | FAILS / FAILS / FAILS | unchanged |
| beta 0.05: warm-proj - lora-u | FAILS / FAILS / WORKS | unchanged |
| lora-u-beta - lora-u, beta 0.05 / 0.1 | UNCLEAR, FAILS, WORKS / FAILS, FAILS, WORKS | unchanged |
| lora-galloc - lora-u, beta 0.05 / 0.1 | WORKS, UNCLEAR, UNCLEAR / UNCLEAR, WORKS, WORKS | unchanged |
| lora-ginit - lora-u, beta 0.05 / 0.1 | UNCLEAR, FAILS, UNCLEAR / WORKS, FAILS, UNCLEAR | unchanged |

Conclusions that changed:

| statement | before | after |
|---|---|---|
| Why HC1 works on planted and global | "comes with the gradient ranks (lora-galloc WORKS, lora-ginit not)" | Global: budget use explains all of it (control +3.7; lora-gboth - control -1.2 FAILS). Planted: budget use explains +0.8 of +1.1; the rest is UNCLEAR. The gradient ranks add nothing measurable at equal spend |
| HC1 caveat | "part of the gain may come from using more of the budget; this was not separated" | Separated (10.2-10.4) |
| digits10 | gain comes with the gradient directions | Same on seeds 0-9; on fresh seeds 10-19 HC1 is UNCLEAR (+0.6) and the directions alone are -0.1 |
| beta 0.05 WORKS of lora-gboth - lora-u | not discussed | Matched by the control (+10.1 digits10, +3.8 global) |
| HC2 global and a GPU plan | "does not yet justify a GPU plan" | By the SPEC's rule it is the setting worth a GPU plan; my caution rests on exploratory evidence; the owner decides |
| warm-proj | "as specified" | "with the factor split from the task instructions (the SPEC does not fix it)" |

## 11. Review round 2 (`verify/E7c_r2/REVIEW.md`), applied by the orchestrator

The second review found no blocking issue. It recomputed 1,616 numbers with 0 mismatches. It also reran 142 rows
with the builder's code and 18 finals with its own independent code, and every one was identical. It added two
exploratory analyses, recorded in `verify/E7c_r2/`. The orchestrator added them to this file as key findings 8
(extended) and 9 and did not rerun them. No pre-registered verdict changes.

- **The extended-grid gain on global does not replicate** (`conf_ext_fresh.py`, `conf_ext_fresh_out.txt`; the
  section 10.4 picks were rerun on seeds 10-19, with 60 new runs plus the builder's fresh rows at the same
  recipes).

  | difference (extended-grid picks) | global, seeds 0-9 | global, seeds 10-19 | global, seeds 0-19 pooled |
  |---|---|---|---|
  | lora-gboth - lora-u (HC1) | +4.1 WORKS | +2.1 [+1.1, +3.0] WORKS | +3.1 [+2.3, +3.9] WORKS |
  | lora-ufill - lora-u (budget only) | +3.1 WORKS | +2.1 [+1.2, +3.0] WORKS | +2.6 [+2.0, +3.3] WORKS |
  | lora-gboth - lora-ufill (all gradient information) | +1.0 [+0.2, +1.7] WORKS | -0.0 [-0.4, +0.3] FAILS | +0.5 [+0.0, +1.0] UNCLEAR |
  | lora-ginit-fill - lora-ufill (directions only) | +1.3 WORKS | +0.2 [-0.3, +0.8] UNCLEAR | +0.8 [+0.3, +1.2] WORKS |

  On fresh seeds the budget-fill control matches the whole HC1 gain on global under the extended grid too. So
  "budget use explains all of the global HC1 gain" holds on the pre-registered grid, and on fresh seeds under
  both grids. The grid dependence of the direction effect is real but smaller than section 10.4 suggests.
- **Pooled seeds 0-19 on the pre-registered grid** (`pooled.py`, `pooled_out.txt`):

  | difference | digits10 | planted | global |
  |---|---|---|---|
  | lora-gboth - lora-u (HC1) | +0.9 [+0.3, +1.5] WORKS | +1.7 [+0.7, +2.9] WORKS | +2.7 [+2.1, +3.4] WORKS |
  | lora-ufill - lora-u (budget only) | +0.0 (same arm) | +1.1 [+0.1, +2.4] WORKS | +3.7 [+3.1, +4.4] WORKS |
  | lora-galloc - lora-ufill (gradient ranks) | -0.2 FAILS | +0.3 UNCLEAR | -0.1 FAILS |
  | lora-gboth - lora-galloc (directions given ranks) | +1.1 [+0.6, +1.6] WORKS | +0.3 UNCLEAR | -0.9 FAILS |
  | lora-gboth - lora-ufill (all gradient information) | +0.9 [+0.3, +1.5] WORKS | +0.6 [-0.1, +1.2] UNCLEAR | -1.0 [-1.5, -0.5] FAILS |

- Nits: "about 10-21 times" more compute is 10.5-21.4 exactly. Two numbers in sections 8 and 9 come from the
  round-1 reviewer, not from `e7c_analyze.py`, and are labelled in place. The round-2 reviewer recomputed one of
  them: -1.1 [-2.0, -0.1] 2/10. The fresh-seed planted value of lora-gboth - lora-ufill sits on the UNCLEAR/WORKS
  boundary: it reads UNCLEAR in 190 of 200 bootstrap seeds.

**What E7c means after both reviews:** when the seed is kept and only low-rank factors are trained,
gradient-chosen ranks add nothing measurable beyond spending the whole budget. Gradient-chosen starting
directions help a little on digits10 (about +1 point over 20 seeds) and not on planted or global. No
gradient-chosen arm beats a small dense net of the same size on digits10 or planted. On global, warm-proj
wins by +0.7 on seeds 0-9, but the win is UNCLEAR on fresh seeds and its recipe sits next to divergence.
