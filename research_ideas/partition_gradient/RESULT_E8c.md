# RESULT E8c: is "the trained W keeps about one W_0 in the K-FAC metric" an artifact?

2026-12-24. SPEC: `SPEC_E8c.md` (pre-registered before any E8c run). CPU only, 1 thread, `nice -n 15`, Python
`~/.venvs/orin/bin/python` (torch 2.14.1). No downloads, no internet. Every number below is printed by
`code/e8c_r1_analyze.py` (output `logs/e8c_r1_analyze.log`) from `results/e8c_*.jsonl`. Its part A runs the unchanged
`code/e8c_analyze.py` (original output `logs/e8c_analyze.log`, reproduced line for line). Its part B prints the
numbers the repair corrected or added. The built-in check also uses E8a's records (`results/e8a_sgd_a.jsonl`,
`results/e8a_sgd_b.jsonl`), read by the run script and stored next to each net.

**Repaired after review round 1** (`verify/E8c_r1/REVIEW.md`), with the round-2 wording corrections in section 10
(`verify/E8c_r2/REVIEW.md`). Round 1: one blocking issue, a wrong sentence in section 4.5.
No record, run or verdict changed. The changes are listed in section 9. The text before the repair is kept in
`logs/RESULT_E8c_before_r1.md`.

## Short answer
- **HE12 (primary): REAL on digits10 and planted, as predicted.** At decay 3e-2, the K-FAC projection of W on its
  own init minus the projection on an unrelated init is +1.003 [+0.908, +1.101] 10/10 (digits10) and
  +4.149 [+2.397, +6.063] 7/7 (planted). Global is not marked: all 10 nets collapsed.
- **HE13: holds on digits10 and planted, as predicted.** The difference is REAL at every damping
  delta in {1e-3, 1e-2, 1e-1}, in both windows. At delta = 0 it is REAL too (reported only).
- **HE14: c_TF is REAL on digits10 and planted, as predicted. c_EF is REAL on both (no prediction).** The exact
  Fisher, without Kronecker factorisation, gives the same picture: c(W_0) is 1.09 / 0.96 (digits10, TF / EF) and
  1.22 / 1.21 (planted).
- **Built-in checks pass.** The 120 retrained nets equal E8a's rows exactly (test, val, train accuracy and loss).
  E8a's c_l is reproduced bit for bit in 720/720 layers. The trace form equals E8a's c_l in fp32 in 630/630 layers
  of the non-collapsed nets.
- **Exploratory, not pre-registered (added after reading the primary results):** on planted a single raw null
  reference is a weak control. With 40 independent null inits per net, the planted HE12 mark is REAL in only 7 of
  40 raw null draws (UNCLEAR 31, ARTIFACT 2). The pre-registered draw is one of the 7. Against the mean of the 40
  nulls, the planted difference is still REAL, +1.090 [+0.382, +1.705] 6/7. Because the null is centred on 0, this
  mostly tests c(W_0) > 0. On digits10 every one of the 40 draws gives REAL. On every task c(W_0) is far more
  stable across nets than a null projection: no null draw clustered as tightly (0/40 in every HE12 cell).
- **Exploratory, post hoc, added in the repair (reviewer's suggestion):** the raw null's wide spread comes from
  its small metric norm (section 4.4). A null rescaled to W_0's metric norm is informative on digits10, where it gives REAL in 40/40 draws and, at
  decay 3e-2, stays below 0.74 c(W_0) in every layer. It is not informative on planted at decay 3e-2: there the
  trained net's metric is nearly rank 1 (S_g, S_h and the exact Fisher each put about 99% or more in one
  direction), so a rescaled null is about +-c(W_0) in each layer and its REAL marks test little more than
  c(W_0) > 0 (review round 2, section 10). The planted finding rests on the pre-registered marks,
  the stability of c(W_0) across nets (sd 0.24; no raw null draw is as tight) and W_0's large metric norm.
- **Exploratory curve (digits10, decay 3e-2, seeds 0-2):** c_KFAC(W_0) is 0.88 at 10% of training (a_t = 0.02)
  and 0.93-1.03 from 20% on. c_plain(W_0) drops to 0.09 at 10% and 0.05 at the end, while a_t reaches 6e-18.

## Symbols
- Layer l of the 5 x 64 ReLU MLP has weight W_l (m x n, outputs x inputs). Layers 0-5: l = 0 is the input layer,
  l = 1..4 are the 64 x 64 hidden-to-hidden layers, l = 5 is the output layer. W = W_T is the trained weight.
- **W_0** = the net's own init, `common.MLP(d_in, [64]*5, n_out, seed=s)`. **W_0'** = the null reference, the same
  layer of `common.MLP(..., seed=50000 + s)`. It is independent of the net and its data.
- **a_T** = the coefficient of W_0 in W_T from E8a's exact SGD recurrence (`e8a_run.aT_sgd`); a_t after t steps.
- **h_i** = the layer's input for training example i. **d_i** = the gradient of example i's loss (true label) with
  respect to the layer's pre-activation (the same convention as E7a's hook: batch-mean gradient x batch size).
- **S_h = mean h h^T, S_g = mean d d^T.** Window **traj30**: the moments `e7a_sweep.train_record_wd` records over
  the last 30% of training steps (E8a's moments). Window **final**: the same moments at the final weights over the
  whole training set (true labels).
- Damping: S' = S + delta x mean(diag S) x I, applied to S_h and S_g, delta in {0, 1e-3, 1e-2, 1e-1}.
- For a reference V (V = W_0 or W_0'):
  - **c_plain(V)** = <W, V> / |V|^2 (Frobenius).
  - **c_KFAC(V; delta, window)** = tr(S_g' W S_h' V^T) / tr(S_g' V S_h' V^T).
  - **c_EF(V)** = sum_i (d_i^T W h_i)(d_i^T V h_i) / sum_i (d_i^T V h_i)^2, at the final weights over the training
    set (empirical Fisher, no factorisation).
  - **c_TF(V)**: the same sums over examples i and 8 label draws r from the net's own predictive distribution
    (softmax for digits10, sigmoid for the binary tasks), generator seed 120000 + s.
  - **c_TFx(V)** (exploratory): the exact expectation of c_TF's two sums over the predictive distribution (sum over
    classes weighted by p_ik), with no sampling noise.
- How the trace form matches E8a's c_l: E8a used c_l = <B W A, B W_0 A> / |B W_0 A|^2 with A = S_h'^1/2,
  B = S_g'^1/2 at delta = 0.01 (`e6c_kfac.sqrt_pair`, symmetric square roots). Then
  <B W A, B V A> = tr(A W^T B B V A) = tr(W^T S_g' V S_h') = tr(S_g' W S_h' V^T). The two forms are equal whenever
  sqrt_pair's eigenvalue floor (1e-12) is inactive; check 2 shows where it is not.
- **Per net**: the mean over the 4 hidden layers l = 1..4. **d** = mean_l c(W_0) - mean_l c(W_0'). Paired over
  seeds with `common.paired_ci`: mean [95% percentile bootstrap CI] wins/n, wins = nets with d > 0.
- Marks for d (units of c): **REAL** mean >= 0.5 and CI lower > 0; **ARTIFACT** CI upper < 0.2; **UNCLEAR**
  otherwise.
- **Collapsed** = train accuracy below chance + 0.05, chance = 0.1 (digits10, 10 classes) or 0.5 (planted, global).
- Decay ids: wd0, wd0.001, wd0.01, wd0.03 = lambda 0, 1e-3, 1e-2, 3e-2 (E7a's / E8a's SGD decays).

## 1. Commands, code identities, exit statuses
All from `code/` as `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -W ignore::UserWarning <script> <args>`.
At most 2 of my processes ran at a time.

| command | what it does | records | log | exit |
|---|---|---|---|---|
| `e8c_run.py selftest` | trace form vs sqrt form; per-example d_i h_i^T vs autograd; exact predictive expectation vs 400 draws; snapshot wrapper bit-equal | `results/e8c_selftest.jsonl` (18) | `logs/e8c_selftest.log` | 0, `SELFTEST PASS` |
| `e8c_run.py nets a digits10,planted all` | 80 nets: retrain, check, all metrics | `results/e8c_nets_a.jsonl` (12560) | `logs/e8c_nets_a.log` | 0, errors 0 |
| `e8c_run.py nets b global all` | 40 nets | `results/e8c_nets_b.jsonl` (6280) | `logs/e8c_nets_b.log` | 0, errors 0 |
| `e8c_run.py curve` | exploratory curve (SPEC section 4) | `results/e8c_curve.jsonl` (399) | `logs/e8c_curve.log` | 0, errors 0 |
| `e8c_nulls.py a digits10,planted all` | exploratory, post hoc: 40 null inits per net | `results/e8c_nulls_a.jsonl` (3920) | `logs/e8c_nulls_a.log` | 0, errors 0 |
| `e8c_nulls.py b global all` | the same for global | `results/e8c_nulls_b.jsonl` (1960) | `logs/e8c_nulls_b.log` | 0, errors 0 |
| `e8c_analyze.py --fig` | every number of the RESULT before the repair, the figure and its CSV | `figures/e8c_curve.png`, `.csv` | `logs/e8c_analyze.log` | 0 |
| `e8c_r1_analyze.py` (repair) | part A: `e8c_analyze.main` unchanged, no figure; part B: the repair numbers (section 9). Reads the JSONL only; writes no records | none | `logs/e8c_r1_analyze.log` | 0 (`EXIT 0`; part A exit 0) |

- Repair analysis identity **4fe46d8e8369dc94** (`e8c_r1_analyze.py`), printed on the first line of
  `logs/e8c_r1_analyze.log`. Part A of that log equals `logs/e8c_analyze.log` line for line, except the last line
  (the figure path, printed only with `--fig`).
- Run code identity **5cc76c9b6e15c834** (`common.code_identity` of `e8c_run.py`, `common.py`, `e6c_kfac.py`,
  `e6d_alloc.py`, `e7a_sweep.py`, `e7b_lib.py`, `e8a_run.py`) on every selftest, net and curve row. Recomputed
  after the runs: unchanged.
- Null-family identity **54952bd46117b134** (the same files plus `e8c_nulls.py`).
- Analysis identity **3f32a425c5f29625** (`e8c_analyze.py`, final version), printed on the first line of
  `logs/e8c_analyze.log`.
- Imported, not copied: `train_record_wd` (`e7a_sweep.py`), `sqrt_pair` and `picked_recipes` (`e6c_kfac.py`),
  `sgd_grid`, `aT_sgd` and `MU` (`e8a_run.py`). No existing script, SPEC, RESULT, record or protected file was edited.
- One row per (net, layer, metric, reference, delta, window), with all configuration fields. Metric values whose
  denominator is 0 or not finite are stored as `value: null` with an `error` field (`undefined: ...`). There are
  772 such rows, all in collapsed nets (section 6). Code errors: 0. No file was superseded or moved, in the first
  round or in the repair.

## 2. Built-in checks (SPEC section 1; all must pass)
- **Retraining equals E8a.** 120/120 nets found in E8a's records. Test, val, train accuracy and train loss are equal
  as floats in 120/120. **Passed.**
- **Trajectory moments equal E8a's.** E8a did not store S_h and S_g. It stored c_l, which depends on both. E8a's own
  formula (`sqrt_pair` at 0.01, fp32 rounding, as `e8a_run.measure`) on my traj30 moments gives E8a's recorded c_l
  bit for bit in **720/720** layers (6 layers x 120 nets). **Passed.**
- **c_KFAC at E8a's damping equals E8a's c_l.** Trace form c_KFAC(W_0; 0.01, traj30) against E8a's c_l:
  - non-collapsed nets: fp32-equal in **630/630** layers, max relative difference 5.7e-8 (fp32 unit roundoff
    6.0e-8). **Passed.**
  - collapsed nets: 0/46 equal, 44 undefined, max relative difference 87. In all 90 layers of these nets,
    0.01 x mean diag(S_g or S_h) is below 1e-10, down to 0. `sqrt_pair` floors eigenvalues at 1e-12, so there E8a's
    c_l is not a K-FAC projection. It is at most 4.8e-9 in absolute value and near the plain projection (median
    relative difference 1.1%). This only touches cells with collapsed nets: E8a's degenerate global wd0.03 cell and
    the collapsed nets in planted wd0.03 and global wd0.01.
  - In non-collapsed nets the smallest 0.01 x mean diag(S_g) is 2.1e-12, above the floor, and the trace form
    equals E8a's sqrt form to 5.9e-8 relative on both references (1260 values). The floor did not change any
    non-collapsed c_l.
- Self-tests (`logs/e8c_selftest.log`): trace form = sqrt form to 3.4e-15 relative; d_i h_i^T = autograd gradient
  of example i's loss w.r.t. W_l to 2.1e-13 relative (every task, untrained and 200-step nets); exact predictive
  expectation vs 400 draws: denominators within 3.5%; the snapshot wrapper leaves training bit-equal.
- Exploratory runs: the null-family run reproduces the primary values for W_0 and the pre-registered null (k = 0)
  exactly (10984 values, difference 0); its 120 nets have E8a's test accuracy (120/120). The 3 curve nets have
  E8a's test accuracy, and their last snapshot equals the final weights.

## 3. Pre-registered hypotheses (decay 3e-2; hidden layers 1-4; final seeds 0-9)
Primary reading: non-collapsed nets; the collapsed nets are reported apart (SPEC section 1, "flagged and reported
separately"). The all-net reading is given beside it. Marks are the same under both readings and under E8a's
test-based collapse rule.

### HE12 (primary, null control): d = c_KFAC(W_0; 0.01, traj30) - c_KFAC(W_0'; 0.01, traj30)

| task | nets | mean c(W_0) | mean c(W_0') | d mean [95% CI] wins/n | mark | predicted |
|---|---|---|---|---|---|---|
| digits10 | 10 | +1.049 | +0.046 | +1.003 [+0.908, +1.101] 10/10 | **REAL** | REAL |
| planted | 7 | +1.213 | -2.936 | +4.149 [+2.397, +6.063] 7/7 | **REAL** | REAL |
| global | 0 (all 10 collapsed) | undefined | undefined | - | not marked | - |

- All nets: digits10 the same; planted +3.631 [+1.876, +5.548] 8/8 REAL (2 collapsed nets undefined, seed 6 gives
  d = 0.000).
- E8a's collapse rule (test < chance + 0.10; drops planted seed 7 as well): planted +3.859 [+2.028, +6.091] 6/6.
- **HE12: REAL on digits10 and planted, as predicted.**
- Caution (section 4.3): on planted the mean of c(W_0') over 7 nets is -2.94. The null is symmetric about 0 by
  construction (c(-V) = -c(V) and the init is symmetric), so this large negative mean is chance. It inflates d.

### HE13 (robustness): HE12's d at every delta and in both windows

| task | window | delta 0 (reported only) | delta 1e-3 | delta 1e-2 | delta 1e-1 |
|---|---|---|---|---|---|
| digits10 | traj30 | +1.004 [+0.907, +1.105] 10/10 REAL | +1.004 [+0.907, +1.105] 10/10 REAL | +1.003 [+0.908, +1.101] 10/10 REAL | +0.983 [+0.902, +1.066] 10/10 REAL |
| digits10 | final | +1.030 [+0.927, +1.130] 10/10 REAL | +1.030 [+0.927, +1.130] 10/10 REAL | +1.028 [+0.927, +1.126] 10/10 REAL | +1.005 [+0.920, +1.089] 10/10 REAL |
| planted | traj30 | +4.664 [+2.296, +7.181] 7/7 REAL | +4.594 [+2.293, +7.027] 7/7 REAL | +4.149 [+2.397, +6.063] 7/7 REAL | +2.995 [+2.238, +3.808] 7/7 REAL |
| planted | final | +3.879 [+0.469, +7.489] 6/7 REAL | +3.957 [+0.839, +7.361] 6/7 REAL | +4.021 [+1.792, +6.527] 7/7 REAL | +3.054 [+2.050, +4.072] 7/7 REAL |

- c(W_0) itself barely moves with delta or window: digits10 1.016-1.080, planted 1.188-1.216 (log).
- **HE13 holds on digits10 and planted (6/6 cells REAL each), as predicted.** Global: undefined (all collapsed).

### HE14 (exact Fisher): the same d with c_TF and with c_EF

| task | metric | mean c(W_0) | mean c(W_0') | d mean [95% CI] wins/n | mark | predicted |
|---|---|---|---|---|---|---|
| digits10 | c_TF | +1.086 | +0.030 | +1.056 [+0.944, +1.171] 10/10 | **REAL** | REAL |
| digits10 | c_EF | +0.958 | +0.011 | +0.947 [+0.841, +1.056] 10/10 | **REAL** | none |
| planted | c_TF | +1.221 | -3.052 | +4.273 [+1.396, +7.561] 6/7 | **REAL** | REAL |
| planted | c_EF | +1.206 | -2.983 | +4.189 [+1.221, +7.542] 6/7 | **REAL** | none |

- All nets on planted: c_TF +2.991 [+0.775, +5.723] 8/10, c_EF +2.932 [+0.690, +5.666] 8/10 (the collapsed nets give
  d about 0).
- c_TFx (exploratory, exact expectation): digits10 +1.054 [+0.932, +1.174], planted +4.298 [+1.461, +7.585]; at
  this decay it agrees with the 8-draw c_TF to within 0.03 in c(W_0).
- **HE14: c_TF REAL on digits10 and planted, as predicted; c_EF REAL on both.** Global: undefined.

### Descriptive item (SPEC section 3, last bullet): every decay, hidden layers 1-4, non-collapsed nets
Each cell: mean c(W_0), then d against W_0' with its mark. The SPEC asked for decays 0 and 1e-3; 1e-2 and 3e-2 are
added for context. For c_plain the SPEC expected tracking of a_T, so "ARTIFACT" there only means CI upper < 0.2.

| task, decay (a_T) | c_plain | c_KFAC traj30 0.01 | c_TF | c_EF |
|---|---|---|---|---|
| digits10, 0 (1) | 1.012; +1.014 REAL | 1.308; +1.370 REAL | 1.357; +1.449 REAL | 1.357; +1.449 REAL |
| digits10, 1e-3 (0.301) | 0.369; +0.371 UNCLEAR | 0.951; +1.007 REAL | 0.955; +0.926 REAL | 0.940; +0.983 REAL |
| digits10, 1e-2 (4.4e-6) | 0.067; +0.068 ARTIFACT | 0.975; +1.047 REAL | 0.981; +1.006 REAL | 0.936; +1.006 REAL |
| digits10, 3e-2 (6.0e-18) | 0.048; +0.048 ARTIFACT | 1.049; +1.003 REAL | 1.086; +1.056 REAL | 0.958; +0.947 REAL |
| planted, 0 (1) | 1.000; +0.998 REAL | 1.407; +1.304 REAL | 0.804; +0.804 REAL | 0.803; +0.731 REAL |
| planted, 1e-3 (0.301) | 0.327; +0.325 UNCLEAR | 1.102; +0.926 REAL | 1.038; +0.765 REAL | 1.049; +0.733 REAL |
| planted, 1e-2 (4.4e-6) | 0.013; +0.013 ARTIFACT | 1.081; +1.593 REAL | 1.147; +1.512 REAL | 1.126; +1.332 REAL |
| planted, 3e-2 (6.0e-18; 7 nets) | 0.007; +0.007 ARTIFACT | 1.213; +4.149 REAL | 1.221; +4.273 REAL | 1.206; +4.189 REAL |
| global, 0 (1) | 1.001; +1.000 REAL | 2.038; +1.728 REAL | 0.384; +0.369 UNCLEAR | 0.434; +0.516 REAL |
| global, 1e-3 (0.134) | 0.171; +0.171 ARTIFACT | 1.321; +1.674 REAL | 0.652; +0.943 REAL | 0.655; +0.950 REAL |
| global, 1e-2 (2.2e-10; 8 nets) | 0.016; +0.016 ARTIFACT | 1.023; +1.262 REAL | 0.914; +1.531 REAL | 0.892; +1.644 REAL |
| global, 3e-2 (4.5e-46; 0 nets) | undefined | undefined | undefined | undefined |

- c_plain(W_0) tracks a_T, as expected, with a small positive excess: c_plain - a_T is 0.012 / 0.069 / 0.067 /
  0.048 on digits10 and at most 0.037 elsewhere (part B, N1a; 0.069 was printed as 0.068 before the repair).
- At decays 1e-2 and 3e-2, c(W_0) is between 0.89 and 1.22 in all three metrics (K-FAC, c_TF, c_EF) on every task
  with defined values. At decay 1e-3 it is 0.94-1.32, except global in the exact Fisher metrics (0.65).
- At decay 0 the metrics disagree on planted and global: K-FAC gives 1.41 and 2.04, the exact Fisher 0.80 and
  0.38-0.43. On digits10 they agree (K-FAC 1.31, c_TF and c_EF 1.36).
- On digits10 at decay 0 the 8-draw c_TF equals c_EF in 10/10 nets: the net is so confident that every drawn label
  is the true one. The exact expectation c_TFx gives 1.286 there (section 4.5).

## 4. Secondary and exploratory items (not pre-registered verdicts)

### 4.1 First (l = 0) and output (l = 5) layers, reported apart (secondary; one layer per net, non-collapsed)
At decay 3e-2, mean c(W_0) / mean c(W_0') and d:

| task | layer | c_KFAC traj30 0.01 | c_TF | c_EF | c_plain |
|---|---|---|---|---|---|
| digits10 | 0 | 0.65 / 0.00, +0.653 REAL | 0.52 / -0.02, +0.540 REAL | 0.37 / -0.02, +0.385 UNCLEAR | 0.05 / 0.00 |
| digits10 | 5 | 0.91 / -0.13, +1.047 REAL | 0.97 / -0.11, +1.084 REAL | 0.85 / -0.02, +0.866 REAL | 0.22 / -0.02 |
| planted | 0 | 0.18 / -0.01, +0.192 UNCLEAR | 0.02 / -0.02, +0.039 ARTIFACT | 0.00 / -0.01, +0.016 ARTIFACT | 0.02 / -0.00 |
| planted | 5 | 2.32 / 2.84, -0.518 UNCLEAR | 4.29 / 7.32, -3.031 UNCLEAR | 2.98 / 5.69, -2.707 UNCLEAR | 0.16 / 0.01 |

- The "about one W_0" reading is a property of the hidden layers. The input layer keeps less (digits10 0.37-0.65)
  or nothing (planted in the Fisher metrics). Every decay is in the log.

### 4.2 Each hidden layer at decay 3e-2 (secondary; c_KFAC traj30 0.01)
- digits10: l = 1..4 give c(W_0) 0.999 / 1.051 / 0.999 / 1.147; d REAL in each (+0.843 to +1.274).
- planted: c(W_0) 0.972 / 1.548 / 1.314 / 1.020; d REAL in l = 2, 3, UNCLEAR in l = 1, 4.

### 4.3 How sharp is one null reference? (exploratory, post hoc; `e8c_nulls.py`)
Motivation, read from the primary records: single-layer null projections c_KFAC(W_0') scatter widely on planted.
At decay 3e-2 their median absolute value is 6.86 (range -18.0 to +13.4), against 0.19 on digits10. By symmetry
the null has mean 0; its spread decides how sharp the control is.

Run: for each of the 120 nets, 40 null inits W_0'(k) = `common.MLP(..., seed=50000 + 1000 k + s)`, k = 0..39
(k = 0 is the pre-registered null). Each metric of section 3 against each. Below, for the HE12 metric:
- marks = the HE12 mark recomputed with each of the 40 null draws;
- sd(c(W_0)) = between-net sd of c(W_0);
- sd(null) = median over nets of the within-net sd of the null over k;
- z = (c(W_0) - mean_k null) / sd_k null, median over nets;
- ">=" = share of all (net, k) null values >= that net's c(W_0);
- "vs mean null" = c(W_0) - mean_k c(W_0'(k)), paired over seeds.

| task, decay | marks over 40 draws (REAL / UNCLEAR / ARTIFACT) | c(W_0) mean, sd | sd(null) | z | >= | vs mean null |
|---|---|---|---|---|---|---|
| digits10, 0 | 40 / 0 / 0 | 1.308, 0.031 | 0.101 | 12.9 | 0.000 | +1.312 [+1.292, +1.332] REAL |
| digits10, 1e-3 | 40 / 0 / 0 | 0.951, 0.027 | 0.108 | 8.9 | 0.000 | +0.955 [+0.937, +0.973] REAL |
| digits10, 1e-2 | 40 / 0 / 0 | 0.975, 0.050 | 0.202 | 4.9 | 0.000 | +0.989 [+0.957, +1.023] REAL |
| digits10, 3e-2 | 40 / 0 / 0 | 1.049, 0.039 | 0.230 | 4.8 | 0.000 | +1.052 [+1.018, +1.084] REAL |
| planted, 0 | 40 / 0 / 0 | 1.407, 0.039 | 0.271 | 5.1 | 0.000 | +1.403 [+1.366, +1.439] REAL |
| planted, 1e-3 | 39 / 1 / 0 | 1.102, 0.061 | 0.674 | 1.8 | 0.052 | +1.143 [+1.100, +1.187] REAL |
| planted, 1e-2 | 17 / 23 / 0 | 1.081, 0.167 | 2.045 | 0.6 | 0.305 | +0.965 [+0.746, +1.192] REAL |
| planted, 3e-2 | 7 / 31 / 2 | 1.213, 0.239 | 4.445 | 0.3 | 0.389 | +1.090 [+0.382, +1.705] 6/7 REAL |
| global, 0 | 40 / 0 / 0 | 2.038, 0.058 | 0.632 | 3.1 | 0.000 | +1.996 [+1.921, +2.058] REAL |
| global, 1e-3 | 38 / 2 / 0 | 1.321, 0.063 | 1.158 | 1.1 | 0.120 | +1.350 [+1.216, +1.497] REAL |
| global, 1e-2 | 17 / 23 / 0 | 1.023, 0.080 | 1.705 | 0.6 | 0.278 | +1.073 [+0.922, +1.217] 8/8 REAL |

- HE13 under each null draw (all six delta > 0 cells REAL with the same k): digits10 40/40, planted 5/40.
- HE14 under each null draw, decay 3e-2: digits10 c_TF 40/40 and c_EF 40/40 REAL; planted c_TF 3/40 (UNCLEAR 36,
  ARTIFACT 1), c_EF 4/40 (UNCLEAR 34, ARTIFACT 2). Against the mean of the 40 nulls, planted c_TF gives
  +6.718 [+0.172, +15.442] 5/7 and c_EF +6.935 [+0.588, +15.388] 6/7. The null mean over 40 draws is still -5.5 (c_TF) and -5.7 (c_EF) there:
  the tails are very heavy (within-net sd 27).
- Stability: in every HE12 cell of the table, **0/40** null draws have a between-net sd as small as that of c(W_0)
  (planted 3e-2: c(W_0) sd 0.239, median null sd 3.78). c(W_0) is a reproducible number; a null projection is not.
- Reading (facts): on digits10 the null control is sharp and the HE12-HE14 marks do not depend on the null draw.
  On planted at decays 1e-2 and 3e-2 (and global at 1e-2) one raw null reference is too noisy to decide by
  itself. The pre-registered REAL on planted came from a favourable raw draw. Two statements survive any raw draw:
  the difference against the averaged null is REAL, and c(W_0) is far more stable than any null.
- The first of these two is weak. The null is centred on 0 by symmetry, so "c(W_0) - mean null" mostly tests
  c(W_0) > 0. On planted 3e-2, c(W_0) against 0 gives +1.213 [+1.059, +1.381] 7/7; against the averaged null it
  gives +1.090 [+0.382, +1.705] 6/7 (part B, N4). The stability statement (0/40 null draws as tight as c(W_0)) is
  the stronger one.
- "Too noisy" and "favourable draw" refer to the raw null. Its spread is set by its small metric norm (4.4).
  Section 4.3b removes that cause.

### 4.3b A null of W_0's metric norm (exploratory, post hoc; added in the repair at the reviewer's suggestion)
**Read with section 10:** this null is informative on digits10 but not on planted at decay 3e-2, where the metric is
nearly rank 1 and a rescaled null is about +-c(W_0) per layer.
Why: |W_0'|_M is much smaller than |W_0|_M (4.4), and c(aV) = c(V) / a. A null with a small metric norm therefore
gives a large, noisy c. Rescaling each null W_0'(k) to W_0's metric norm removes this:
c_matched(k) = c(W_0'(k)) x sqrt(den(W_0'(k)) / den(W_0)), where den(V) = |V|_M^2 is the denominator of c in that
metric. Comparing c(W_0) with c_matched(k) is the same as comparing the metric cosines cos_M(W, W_0) and
cos_M(W, W_0'(k)), with cos_M(W, V) = <W, V>_M / (|W|_M |V|_M). Each layer is rescaled separately; then the mean over
layers 1-4 is taken per net. Same 40 nulls per net (`results/e8c_nulls_*.jsonl`), non-collapsed nets, no new run.
Columns as in 4.3; "margin" = the smallest per-net value of c(W_0) - max_k c_matched(k).

| task, decay | metric | sd(null) raw -> matched | z raw -> matched, median [min] | matched nulls >= c(W_0) | margin | marks over 40 matched draws (R/U/A) | c(W_0) - mean_k c_matched(k) |
|---|---|---|---|---|---|---|---|
| digits10, 3e-2 | HE12 | 0.230 -> 0.104 | 4.8 [3.8] -> 10.3 [9.2] | 0/400 | +0.746 | 40/0/0 | +1.048 [+1.021, +1.074] 10/10 REAL |
| planted, 1e-2 | HE12 | 2.045 -> 0.372 | 0.6 [0.2] -> 3.1 [2.3] | 0/400 | +0.121 | 40/0/0 | +1.082 [+1.008, +1.164] 10/10 REAL |
| planted, 3e-2 | HE12 | 4.445 -> 0.447 | 0.3 [-0.2] -> 2.4 [1.8] | 0/280 | +0.070 | 40/0/0 | +1.233 [+1.034, +1.412] 7/7 REAL |
| planted, 3e-2 | c_TF | 26.733 -> 0.533 | 0.1 [-0.1] -> 2.2 [1.6] | 0/280 | +0.041 | 40/0/0 | +1.242 [+1.037, +1.440] 7/7 REAL |
| planted, 3e-2 | c_EF | 26.834 -> 0.532 | 0.1 [-0.0] -> 2.2 [1.5] | 0/280 | +0.012 | 40/0/0 | +1.227 [+1.025, +1.426] 7/7 REAL |
| global, 1e-2 | HE12 | 1.705 -> 0.252 | 0.6 [0.4] -> 4.0 [3.5] | 0/320 | +0.366 | 40/0/0 | +1.034 [+0.986, +1.084] 8/8 REAL |

- HE12 metric: REAL in 40/40 matched draws in all 11 (task, decay) cells, and no matched null reaches c(W_0) in any
  net. HE13 under each matched draw (all six delta > 0 cells REAL with the same k): digits10 40/40, planted 40/40.
  HE14 at 3e-2: c_TF and c_EF REAL in 40/40 matched draws on digits10 and on planted.
- One exception, at a decay outside the hypotheses: global at decay 0 in the exact Fisher metrics (c_TF 0/40 REAL,
  UNCLEAR 40; c_EF 3/40 REAL, UNCLEAR 37). There c(W_0) itself is only 0.38-0.43, below REAL's 0.5 threshold,
  although no matched null reaches it.
- On planted 3e-2 the margin is small in absolute terms: in the worst net the largest of the 40 matched nulls is
  0.070 (HE12), 0.041 (c_TF) and 0.012 (c_EF) below c(W_0). The median z is 2.2-2.4.
- These numbers agree with the reviewer's own computation (`verify/E8c_r1/logs/matched_null.log`).
- Caveat (the reviewer's; not tested here): the rescaled null gives an unrelated init W_0's metric norm, but not
  W_0's alignment with the high-metric directions. It may therefore be anti-conservative, while the raw null is
  conservative. Both are reported: the planted HE12 mark is REAL in 40/40 matched draws and in 7/40 raw draws.

### 4.4 W_0 is large in the trained net's metric (secondary diagnostic)
|W_0|_M^2 / |W_0'|_M^2 = den(W_0) / den(W_0') in the K-FAC metric (0.01, traj30), hidden layers, non-collapsed nets,
median [min, max] with the pre-registered null:
- digits10: 1.83 / 2.85 / 4.48 / 4.15 at decays 0 / 1e-3 / 1e-2 / 3e-2;
- planted: 2.28 / 4.22 / 9.88 / 30.4 [1.35, 494];
- global: 3.60 / 10.0 / 30.6 (decays 0 / 1e-3 / 1e-2).

Over all 40 null draws: planted 3e-2 median 24.05 [5%: 2.07, 95%: 477] (part B, N1b; printed as 24.1 before the
repair). The trained net's metric weights W_0 far more
than an unrelated init. A small |W_0'|_M is why the null projections scatter so widely. This is a measured fact;
why the metric aligns with W_0 is not tested here.

### 4.5 The 8-draw c_TF, the exact expectation and c_EF
- digits10 at decay 0: 8-draw c_TF = c_EF in 10/10 nets (every drawn label equals the true label). The exact
  expectation c_TFx is 1.286 against 1.357. At every other (task, decay) they are equal in no net (0/10; 0/7 on
  planted 3e-2; 0/8 on global 1e-2): c_TF and c_EF differ in every one of these nets (part B, B1). At a relative
  tolerance of 1e-12 they differ in all 12 values (6 layers x 2 references) of every such net. The median over nets
  of |c_TF(W_0) - c_EF(W_0)| (layers 1-4 mean) is 0.012-0.130. (Corrected in the repair: before, this sentence
  said "the two differ in 0/10 nets", the opposite of the records.)
- At decay 3e-2, c_TF and c_TFx agree: digits10 1.086 vs 1.081, planted 1.221 vs 1.222 (mean c(W_0)).
- The SPEC warned that a few examples might dominate c_EF. Share of the largest single example in
  sum_i (d_i^T W_0 h_i)^2 (hidden layers, median [max]): digits10 0.130 [0.253] at decay 0, 0.037 [0.225] at 3e-2;
  planted 0.008 [0.013] at 3e-2. Domination is mild except digits10 at decay 0.

### 4.6 Exploratory curve (SPEC section 4): digits10, decay 3e-2, seeds 0-2
Weights at every 10% of the 4000 steps, measured in the final net's traj30 metric (delta 0.01). Mean over 3 seeds
and layers 1-4. The min-max over the 12 layer values is given for c_KFAC(W_0).

| fraction | a_t | c_plain(W_0) | c_KFAC(W_0) [min, max] | c_plain(W_0') | c_KFAC(W_0') |
|---|---|---|---|---|---|
| 0 | 1 | +1.000 | +1.000 [+1.000, +1.000] | -0.002 | +0.119 |
| 0.1 | 0.0209 | +0.093 | +0.881 [+0.764, +0.961] | +0.001 | +0.130 |
| 0.2 | 3.9e-4 | +0.065 | +0.934 [+0.812, +1.019] | +0.001 | +0.130 |
| 0.3 | 7.4e-6 | +0.062 | +0.968 [+0.834, +1.063] | +0.001 | +0.123 |
| 0.5 | 2.6e-9 | +0.058 | +1.015 [+0.868, +1.120] | +0.001 | +0.124 |
| 0.7 | 9.1e-13 | +0.054 | +1.032 [+0.871, +1.148] | +0.001 | +0.127 |
| 1.0 | 6.0e-18 | +0.050 | +1.026 [+0.869, +1.152] | +0.001 | +0.132 |

(All 11 points are in the log and in `figures/e8c_curve.csv`; figure `figures/e8c_curve.png`.)
- c_KFAC(W_0) stays near 1 throughout (0.88 at its lowest, at 10%), while a_t falls by 18 orders of magnitude.
  This fits the rebuild hypothesis's first prediction.
- c_plain(W_0) falls fast at first: 0.093 at 10%, where a_t = 0.021. Then it levels off. From 20% on it stays
  between 0.050 and 0.065, while a_t falls from 3.9e-4 to 6e-18 (part B, N2). The second prediction (c_plain falls
  like a_t) does not hold as stated. c_plain keeps a small positive part that a_t does not have. The same excess
  appears in the descriptive item (c_plain - a_T = 0.048 on digits10 at 3e-2). (Reworded in the repair: before,
  this bullet said the prediction "holds only roughly".)
- The curve fits the rebuild hypothesis's first prediction, not its second as stated. It does not test the
  hypothesis: 3 nets, one task, and no intervention on the gradient. The hypothesis stays a hypothesis.

## 5. Costs
- Primary: 120 nets, 400,000 optimiser steps (batch 64). Training 2.1 CPU-minutes. Final-window and Fisher
  measurements 0.10 CPU-minutes. Total per-net time 2.2 CPU-minutes. Rows written 17:46:50-17:48:32 with two
  processes. Selftest rows 17:46:22-17:46:27; curve rows 17:47:29-17:47:31 (each run under 1.5 minutes).
- Exploratory null family: 120 nets retrained, 3.8 CPU-minutes, 17:52:41-17:55:14 with two processes.
- Analysis: under 1 minute. All runs together took about 10 minutes of wall clock (17:45-17:55).
- Repair: no new runs. `e8c_r1_analyze.py` (parts A and B) takes 6 s of wall clock; its rerun gives an identical
  log.

## 6. Collapsed nets and failures
- **Collapsed (train accuracy < chance + 0.05): 15 nets**:
  - planted wd0.03: seeds 2, 6, 9 (train accuracy 0.495, 0.506, 0.505);
  - global wd0.01: seeds 0, 8;
  - global wd0.03: all 10.
- E8a's test-based rule flags 16. The difference is planted wd0.03 seed 7: train accuracy 0.593, test 0.595. It is
  not collapsed under the SPEC's train rule. HE12 without it is in section 3.
- Undefined values: 772 metric rows, all in collapsed nets. In those nets W is numerically 0 and S_g or S_h is 0 or
  about 1e-70:
  - global wd0.03: 560 K-FAC, 60 EF, 60 TF and 60 TFx rows;
  - planted wd0.03: 32 K-FAC rows (seeds 2 and 9).
  Planted seed 6 (collapsed) has defined values, all about 0.
- Diverged nets: 0. Code errors: 0, in every run.

## 7. Deviations from the SPEC
1. **Which nets carry the marks.** The SPEC says collapsed nets are "flagged and reported separately". I read this
   as: marks on non-collapsed nets, collapsed nets reported apart. I fixed this in the analysis script before
   running it, but after the run logs had printed per-net values. The all-net reading and E8a's collapse rule are
   shown beside every primary mark; the marks are the same under all three.
2. **Chance level** for the collapse rule: 1/K = 0.1 for digits10 and 0.5 for the binary tasks (E8a's convention).
3. **Precision.** The final-window moments, c_EF, c_TF and c_TFx are computed on a float64 copy of the final
   float32 net. In float32, a true-class probability within 6e-8 of 1 rounds to 1 and sets that example's gradient
   to 0. The traj30 moments are E8a's (float32 forward, accumulated in float64).
4. **c_TF sampling.** torch.multinomial (digits10) or torch.bernoulli (binary) on the float32 predictive
   probabilities; one generator, seed 120000 + s; 8 draws in order, each over all training examples.
5. **Undefined values** (zero or non-finite denominator) are stored as null with an `error` field, not as numbers.
   A net with any undefined hidden layer is left out of that cell and counted.
6. **HE13 "holds"** is read as: all six cells with delta > 0 (3 deltas x 2 windows) REAL.
7. **The descriptive item** is also reported at decay 1e-2 and for c_EF and c_KFAC (final). The SPEC listed decays
   0 and 1e-3 and the metrics c_KFAC, c_TF and c_plain.
8. **Added, exploratory:** c_TFx (exact expectation over the predictive distribution); the null family of 40 inits
   per net (`e8c_nulls.py`, decided after reading the primary results); the metric-norm ratio (4.4); the c_EF
   top-example share (4.5).
9. **Exploratory curve:** the weights are copied by wrapping `common.sgd_steps` for that call only. The wrapper calls
   the original hook first and does not touch the model. Training is bit-equal (selftest). The 11 snapshots are
   0, 10%, ..., 100% of the steps.
10. **Analysis edits after its first run**, none changing a pre-registered mark: the check split by collapse; the
    E8a-rule line in HE12; the TF = EF count; the metric-norm ratio; the null-family section; E8a's c_l against
    c_plain in collapsed nets; costs of the exploratory runs and the selftest; the figure's axis label.
11. **"Trajectory moments equal E8a's"** (SPEC section 1) could not be checked directly: E8a stored no moments.
    It is checked through E8a's c_l, which depends on both moments: E8a's own formula on my traj30 moments gives
    E8a's recorded c_l bit for bit in 720/720 layers (section 2). This is a proxy, not a direct comparison. (Added
    in the repair, reviewer's N6.)
12. **Added in the repair, exploratory and post hoc** (`e8c_r1_analyze.py` part B): the null rescaled to W_0's
    metric norm (4.3b); c(W_0) against 0 (4.3); the TF = EF count by value and at a second tolerance (4.5). They
    use the existing records only. No pre-registered hypothesis, mark or rule was changed.

## 8. What I could not do
- Nothing from the SPEC was cut; the exploratory curve was run.
- Global has no informative decay-3e-2 point (all 10 nets collapse), as in E8a. Its HE12-HE14 cells are undefined.
- The paired bootstrap CI assumes the per-net differences are not too heavy-tailed. On planted at strong decay the
  null is very heavy-tailed (section 4.3), so its single-null CIs are unreliable.
- The rebuild hypothesis was not tested beyond the 3-net curve.
- Whether the norm-matched null (4.3b) is anti-conservative was not tested. A null that also matches W_0's
  alignment with the metric would need new runs; none were made in the repair.
- The reviewer's confound probes (centred S_h, the mean direction, permuted or sign-flipped W_0) were not rerun by
  me. They are cited as the reviewer's measurements only.
- Only small MLPs on three toy tasks, CPU only.

## 9. Repair after review round 1
Review: `verify/E8c_r1/REVIEW.md`. The reviewer checked 711 numbers (3 mismatches) and reran 7693 rows
independently (all matching). One blocking issue and seven non-blocking ones.

What I did:
- I checked each issue against the records with a new script, `code/e8c_r1_analyze.py` (identity 4fe46d8e8369dc94;
  log `logs/e8c_r1_analyze.log`, exit 0). Its part A reruns the unchanged `e8c_analyze.py` and reproduces
  `logs/e8c_analyze.log` line for line. Its part B prints the repair numbers.
- No run script had a defect. So no code was fixed and no run was repeated. No record was affected, so nothing was
  moved to `results/superseded/`. The text before the repair is in `logs/RESULT_E8c_before_r1.md`.

| issue | real? | evidence | what changed |
|---|---|---|---|
| B1 (blocking): 4.5 says the 8-draw c_TF and c_EF "differ in 0/10 nets" | yes | base log, section "c_TF (8 draws) equal to c_EF": equal in 0/10 (0/7 planted 3e-2, 0/8 global 1e-2) in every cell except digits10 decay 0 (10/10). Part B, B1: at tolerance 1e-12 all 12 values differ in every one of these nets | 4.5 corrected. Cause: the RESULT turned the log's "equal in 0/N" into "differ in 0/N". Code and records were right |
| N1: two rounding misses | yes | part B, N1a: c_plain - a_T = 0.06852; N1b: median 24.0485 | 0.068 -> 0.069 (section 3, descriptive bullet); 24.1 -> 24.05 (4.4) |
| N2: 4.6 contradicts itself | yes | part B, N2: c_plain 0.093 at 10%, 0.050-0.065 from 20% on, while a_t reaches 6e-18 | 4.6 now says the second prediction does not hold as stated |
| N3: a null of W_0's metric norm is firmer on planted | numbers recomputed and agree; but on planted 3e-2 this null is not informative (metric nearly rank 1; review round 2, section 10) | part B, N3 | new section 4.3b. "Fragile", "too noisy" and "favourable draw" now say "raw null" (short answer, 4.3, summary table, closing paragraph) |
| N4: "REAL against the averaged null" mostly tests c(W_0) > 0 | yes | part B, N4: planted 3e-2, c(W_0) against 0 +1.213 [+1.059, +1.381] 7/7; against the averaged null +1.090 [+0.382, +1.705] 6/7 | sentences added in the short answer and 4.3 |
| N5: name the checks behind "not an artifact" | yes | sections 2, 3 (HE13, HE14) and 4.5 | the closing paragraph names the five checks. It cites the reviewer's probes as the reviewer's |
| N6: the "moments equal E8a's" check is a proxy | yes | E8a stored no moments | deviation 11 |
| N7: `common.loss_fn` gives a float32 loss for binary tasks with float64 logits | yes, but no effect on any E8c number | the builder's d_i uses hand-written float64 output gradients (`e8c_run.py`, `output_grads`). I checked one case: with a float64 logit, the BCE loss is float32 but its gradient is float64 and equals sigmoid(x) - y exactly. So the selftest gradient check (2.1e-13) is not affected either | note only |

Verdicts before and after the repair (decay 3e-2, non-collapsed nets):

| item | before | after |
|---|---|---|
| Built-in check | passed | passed (unchanged) |
| HE12 digits10 | REAL, +1.003 [+0.908, +1.101] 10/10 | unchanged |
| HE12 planted | REAL, +4.149 [+2.397, +6.063] 7/7 | unchanged |
| HE12 global | not marked (all 10 collapsed) | unchanged |
| HE13 digits10 | holds (6/6 cells REAL) | unchanged |
| HE13 planted | holds (6/6 cells REAL) | unchanged |
| HE14 c_TF digits10 | REAL, +1.056 [+0.944, +1.171] 10/10 | unchanged |
| HE14 c_TF planted | REAL, +4.273 [+1.396, +7.561] 6/7 | unchanged |
| HE14 c_EF digits10 (no prediction) | REAL, +0.947 [+0.841, +1.056] 10/10 | unchanged |
| HE14 c_EF planted (no prediction) | REAL, +4.189 [+1.221, +7.542] 6/7 | unchanged |
| HE14 global | undefined (all collapsed) | unchanged |

## Summary

| test | question | verdict |
|---|---|---|
| Built-in check | retrained nets, moments and c_l equal E8a's | **passed**: 120/120 nets; c_l 720/720 bit for bit; trace form fp32-equal 630/630 in non-collapsed nets (collapsed nets: E8a's c_l was set by sqrt_pair's eigenvalue floor) |
| HE12 (primary) | c_KFAC(W_0) - c_KFAC(W_0'), 0.01, traj30, decay 3e-2 | **REAL** on digits10 (+1.003) and planted (+4.149), as predicted; global not marked (all collapsed) |
| HE13 | REAL at delta 1e-3, 1e-2, 1e-1 in both windows | **holds** on digits10 and planted, as predicted |
| HE14 | the same with c_TF and c_EF | c_TF **REAL** on digits10 and planted (as predicted); c_EF **REAL** on both (no prediction) |
| Exploratory | marks under 40 raw null draws | digits10 REAL in 40/40 for HE12, HE13, HE14; planted HE12 7/40, HE13 5/40, HE14 c_TF 3/40, c_EF 4/40 |
| Exploratory (repair) | marks under 40 nulls rescaled to W_0's metric norm | informative on digits10: REAL in 40/40, no matched null above 0.74 c(W_0) in any layer; **not informative on planted 3e-2** (metric nearly rank 1, so the rescaled null is about +-c(W_0) per layer) |

**Does E8a's HE3 finding stand as measured?** Yes. The number stands in the K-FAC metric that E8a used, and also in
the exact empirical and true Fisher metrics (c_EF, c_TF). It does not hold in the plain Frobenius metric, where the
init is gone as a_T predicts, apart from a small excess (c_plain(W_0) 0.048 on digits10 at decay 3e-2). That the
value is not an artifact of how it was computed rests on five checks. (1) Reproduction: E8a's c_l is reproduced bit
for bit in 720/720 layers. (2) Damping: the difference is REAL at every delta from 0 to 0.1 (HE13). (3) Window: the
last 30% of training and the final weights give the same (HE13). (4) Kronecker factorisation: c_EF and c_TF use none
and give the same value at strong decay (HE14); this check is informative on digits10 but not on planted at 3e-2,
where the K-FAC and exact Fisher metrics coincide (both nearly rank 1), so HE14 repeats HE12 there. (5) A few dominant examples: the largest single example carries a
median 3.7% of c_EF's denominator on digits10 at 3e-2, and 0.8% on planted (4.5). The reviewer's own probes, not
rerun by me, add two more: with the mean-activation direction removed from S_h, c(W_0) stays at 1.10 (digits10) and
1.19 (planted); permuted or sign-flipped copies of W_0 give about 0 (-0.2 to +0.2) on digits10. On digits10 at decay 3e-2
the trained W projects about 1.0 onto its own init: K-FAC 1.05, c_TF 1.09, c_EF 0.96, against 0.01-0.05 for an
unrelated init. The HE12-HE14 marks there are REAL with every one of 40 null draws, raw or norm-matched. On planted
c(W_0) is also stable at about 1.2 in K-FAC, c_TF and c_EF (between-net sd 0.24), and the pre-registered marks are
REAL. Against the raw null (an unrelated init at its own, much smaller metric norm; sd about 4 per net) the margin
is fragile: only 7 of 40 raw draws give REAL, so "well above a raw null reference" does not hold net by net. A null
rescaled to W_0's metric norm does not help on planted at 3e-2: the metric there is nearly rank 1, so c(W_0) is W's
coordinate along one direction per layer divided by W_0's, and the rescaled null tests little more than c(W_0) > 0.
The planted finding rests on the pre-registered marks, the stability of c(W_0) across nets and W_0's large metric
norm. On digits10 the scope is also narrow: 16 of 4,096 K-FAC eigen-pairs carry 88% of the metric weight of W_0
and 64 carry 99.5%; c(W_0) is about 1 in those directions and about 0 beyond the top 64, as c_plain = 0.05 says. The finding is about the hidden layers: the
input layer keeps less (digits10 0.37-0.65; planted about 0 in the Fisher metrics). At decay 0 the K-FAC and exact
Fisher values disagree (global 2.04 vs 0.38), so "about one W_0" depends on the metric there. Why W keeps its init
in these metrics is not established. The exploratory curve fits the rebuild hypothesis's first prediction
(c_KFAC(W_0) already 0.88 at 10% of training, where a_t = 0.02), but not its second, and the hypothesis remains
untested.

## 10. Review round 2 (`verify/E8c_r2/REVIEW.md`), applied by the orchestrator
The round-2 reviewer confirmed the round-1 repair (965 numbers checked; 18,840 of 18,840 net and metric rows, 1,372
null-family rows and 396 curve rows bit-equal on rerun; an independent reimplementation within 2.8e-12) and every
pre-registered verdict. One blocking issue, wording only, applied above in the short answer, section 4.3b's
reading, the summary table and the closing paragraph:
- **On planted at decay 3e-2 the trained net's metric is nearly rank 1.** In the median layer S_g' and S_h' each put
  99% of their trace in one eigenvalue (the cap that 1% damping allows); the exact empirical Fisher (4096 x 4096,
  two nets, two layers) has effective rank 1.0. A null rescaled to W_0's metric norm is then about +-c(W_0) in every
  layer (median |ratio| 0.92-1.00; 25-35% of matched draws exceed 0.9 c(W_0)), so its 40/40 REAL marks test little
  more than c(W_0) > 0, and the K-FAC and exact-Fisher metrics coincide (HE14 repeats HE12 there). On digits10 the
  rescaled null is informative (no matched null above 0.74 c(W_0) in any layer).
- What still supports planted: c(W_0) is stable across nets (sd 0.24), no raw null draw is as tight (0/40), and
  W_0's metric norm is far larger than an unrelated init's.
- Scope on digits10 (non-blocking N1): c(W_0) of about 1 holds in the 16-64 directions that carry the trained
  metric; beyond the top 64 eigen-pairs it is -0.01.
- Further confound probes by the reviewer, all still REAL against the null at decay 3e-2 (digits10 / planted):
  S_h centred 1.098 / 1.192; bias included in the metric 1.049 / 1.157; c_EF with the top 1% or 10% of examples
  dropped 1.071 / 1.323 and 1.210 / 1.249; metric cosine cos_M(W, W_0) 0.913 / 0.946 against 0.013 / -0.319 for an
  unrelated init.
- Rounding (not applied in the tables): global 1e-3 c_EF is 0.655 (printed 0.65); the null-family cost is 3.73
  CPU-minutes (printed 3.8).
- No pre-registered verdict and no recorded number changed.
