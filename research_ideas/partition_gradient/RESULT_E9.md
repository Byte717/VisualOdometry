# RESULT E9: equal bytes with every pipeline's weight decay tuned, the small dense rival included

2026-12-24. SPEC: `SPEC_E9.md` (pre-registered before any E9 run). CPU only, 1 thread, `nice -n 15`, Python
`~/.venvs/orin/bin/python` (torch 2.14). No downloads, no internet, no literature search. No novelty claim.
Every number below is printed by `code/e9_analyze.py` from `results/e9_*.jsonl` (its output: `logs/e9_analyze.log`).
The checks also read E7a, E7b, E8a and E8b records (read-only). Test accuracy, final seeds 0-9, unless stated.

**Short answer.**
- **HE9 (primary), all-bytes accounting, beta 0.05.** Best compression pipeline minus best small rival:
  digits10 +0.2 [-0.5, +0.9] 5/10, **UNCLEAR** (predicted WORKS); planted -5.2 [-6.6, -3.8] 0/10, **FAILS,
  HURTS**; global -1.2 [-2.3, -0.3] 2/10, **FAILS, HURTS**. Once both sides search weight decay and every byte is
  counted, the compressed 5 x 64 net only ties the small rival on digits10 and loses on planted and global.
- **HE10.** Best seed-using minus best no-seed pipeline: digits10 -0.0 [-0.1, +0.0] 0/10, **FAILS**; planted +1.2
  [-1.0, +3.1] 7/10, **UNCLEAR**; global -1.6 [-2.1, -0.9] 1/10, **FAILS, HURTS**. On digits10 the best seed-using pick is
  `seedA-q` at decay 1e-2, where a_T = 4.4e-6, so the stored seed has almost no weight in the net.
- **HE11.** Rival picked with the decay search minus rival picked at decay 0: digits10 +1.6 [+0.8, +2.1] 9/10,
  **WORKS**; planted and global +0.0, **FAILS** (the decay search picked decay 0 there, the same configuration).
- Only 3 of the 9 pre-registered predictions were met (HE9 planted and global, HE10 global).
- All four built-in checks passed exactly (section 2).

## Symbols
- A layer's weight is an m x n matrix (out x in). W_0 = its seeded random start (`common.MLP(..., seed=s)`), W = the
  trained weight. The base net is 5 hidden layers of width 64 (6 weight matrices, layer 5 = output layer).
- lambda = coupled L2 weight decay (torch SGD `weight_decay`, all parameters, momentum mu = 0.9), lambda in
  {0, 1e-3, 1e-2, 3e-2}. eta = learning rate, T = steps. Recipes (E6a): digits10 eta 0.03, T 4000; planted 0.03,
  4000; global 0.1, 2000.
- a_T = the coefficient of W_0 in W_T, from E8a's data-free recurrence `e8a_run.aT_sgd` (b_t = mu b_{t-1} +
  lambda a_t, a_{t+1} = a_t - eta b_t, a_0 = 1). Example: digits10 and planted, lambda 1e-3 / 1e-2 / 3e-2 give
  a_T = 0.301 / 4.4e-6 / 6.0e-18.
- S_h, S_g = K-FAC moments of a layer's inputs and output gradients over the last 30% of training. A = S_h^1/2,
  B = S_g^1/2, damped (`e6c_kfac.sqrt_pair`). G = B^T B.
- X = the matrix an arm truncates (W, W - W_0 or W - a_T W_0). sigma_k = the singular values of B X A. A component
  k is a pair (u_k, v_k) of lengths m and n; the stored update is U V with U = [u_1 .. u_r]. r_l = rank kept in layer l.
- b = bits per stored value, b in {3, 4, 8}. A low-rank component costs ceil(m b / 8) + ceil(n b / 8) + 8 bytes (two
  fp32 scales).
- Arms (all: E7b's greedy allocation by sigma^2 per byte at the b-bit cost, then E8b's refit: quantise U, refit
  V in the K-FAC metric, quantise V; biases stored in fp32):
  - `W-q`: truncate W itself in the K-FAC metric (base 0, no seed).
  - `seed-q`: W_0 + truncation of W - W_0.
  - `seedA-q`: a_T W_0 + truncation of W - a_T W_0. At lambda 0, a_T = 1 and `seedA-q` is the same net as `seed-q`.
- Pipeline configuration = (lambda, arm, b): 36 per task, beta and accounting. Seed-using = `seed-q`, `seedA-q`.
- Small rivals, trained from scratch (5 hidden layers of equal width w, SGD momentum 0.9, batch 64, E7b's init and
  stream, plus coupled L2 decay lambda): `small` (fp32) and `small-q8` (trained in fp32, then int8 per row with one
  fp32 scale per row). Configuration = (kind, lr in {0.01, 0.03, 0.1}, steps in {2000, 4000, 8000}, lambda): 72.
- beta = budget fraction. Budget = floor(beta x 4 x sum_l m_l n_l) bytes of the dense 5 x 64 net: digits10 2640 /
  4224 / 8448 and planted, global 2216 / 3545 / 7091 for beta = 1/32 / 0.05 / 0.1.
- Accountings. **all-bytes (primary)**: arms count seed (8 bytes, seed arms only) + factor bytes + fp32 biases of
  the 5 x 64 net (1320 bytes on digits10, 1284 on planted and global) + 1 byte per layer for r_l (6 bytes). Rivals
  count weights (4 bytes each, or 1 byte each + 4 bytes per row) + fp32 biases. **weights (secondary, E7b's)**:
  biases and rank bytes not counted.
- Differences are test accuracy in points (100 x accuracy), paired by final seed: mean [95% percentile bootstrap
  CI] wins/n (`common.paired_ci`). Marks: **WORKS** if mean >= +0.5 and CI lower > 0; **FAILS** if CI upper <
  +0.5; **UNCLEAR** otherwise; **HURTS** if mean <= -0.5 and CI upper < 0. HURTS implies FAILS; I print "FAILS,
  HURTS". A prediction is met if the WORKS / FAILS / UNCLEAR word matches.
- Near tie = the runner-up configuration is within 0.1 points of the pick's mean val (on digits10, 0.093 points =
  one correct answer out of 3 x 359).

## 1. Commands, code identities, exit statuses

All run from `code/` as `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -W ignore::UserWarning <script> <args>`
(the warning filter hides PyTorch's full-backward-hook notice only). At most 2 of my processes ran at a time.

| command | what it does | records | log | exit |
|---|---|---|---|---|
| `e9_test_bytes.py` | built-in check 3: 119 unit tests (bytes, widths, tie order, marks) | - | `logs/e9_test_bytes.log` | 0, ALL PASS |
| `e9_run.py smoke` | 2 nets and 2 small runs, nothing recorded | - | `logs/e9_smoke.log` | 0 |
| `e9_run.py comp tune` | 36 base nets (tuning seeds 100-102), 54 arm rows each, val only | `results/e9_comp_tune.jsonl` (1980 rows) | `logs/e9_comp_tune.log` | 0 (`EXIT 0`) |
| `e9_run.py comp final` | 108 compression picks first, then 120 base nets (seeds 0-9), 54 arm rows each (val + test), checks 1 and 2 | `results/e9_comp_final.jsonl` (6708) | `logs/e9_comp_final.log` | 0 (`EXIT 0`) |
| `e9_run.py small tune a digits10,planted` | rival tuning runs, 19 widths x 3 lr x 4 lambda x 3 seeds, plus the nesting check | `results/e9_small_tune_a.jsonl` (2737) | `logs/e9_small_tune_a.log` | 0 (`EXIT 0`) |
| `e9_run.py small tune b global` | the same for global, 10 widths | `results/e9_small_tune_b.jsonl` (1440) | `logs/e9_small_tune_b.log` | 0 (`EXIT 0`) |
| `e9_run.py small final f0 0 2` | 72 rival picks first, then shard 0 of the 50 final configurations (seeds 0-9) | `results/e9_small_final_f0.jsonl` (332) | `logs/e9_small_final_f0.log` | 0 (`EXIT 0`) |
| `e9_run.py small final f1 1 2` | shard 1 of the 50 final configurations | `results/e9_small_final_f1.jsonl` (260) | `logs/e9_small_final_f1.log` | 0 (`EXIT 0`) |
| `e9_analyze.py --figure` | every number here, the figure and its CSV | `figures/e9_picked_vs_beta.png`, `.csv` | `logs/e9_analyze.log` | 0 |

- Code identity of every record: **fcf6a825e529f3e3** (`common.code_identity` of `e9_run.py`, `e9_lib.py`,
  `common.py`, `e7b_lib.py`, `e8b_lib.py`, `e6c_kfac.py`, `e7a_sweep.py`, `e8a_run.py`, `e6d_alloc.py`). The analysis
  recomputes it from the current files and gets the same value.
- New code: `code/e9_lib.py` (library), `e9_test_bytes.py`, `e9_run.py`, `e9_analyze.py`. Imported, not copied:
  `e7a_sweep.train_record_wd`, `e8a_run.aT_sgd`, `e6c_kfac.sqrt_pair` / `picked_recipes`, and from `e7b_lib` /
  `e8b_lib` the budget, greedy, whitened SVD, balanced factors, b-bit quantisation, `refit_V`, `layer_factors`,
  `component_bytes`, `quantise_rows`, `set_and_eval`.
- Base nets (state dict, W_0, S_h, S_g) are cached in `results/e9_nets/` (156 files, 75 MB, git-ignored `*.pt`).
- Wall clock: 17:00-17:21 for all runs. Rows with an `error` field: 0 of 13457. No JSONL was moved to
  `results/superseded/`.

## 2. Built-in checks (all passed)

- **Check 1** (required: lambda 0, `seed-q`, b 4 and 8, weights accounting, beta 0.05, equals E8b's `q4-refit` /
  `q8-refit`): ranks, bytes, val and test equal in 10/10 final seeds per task and b (60/60). Extra: the same holds
  at beta 1/32 and 0.1 and for b = 3 against `q3-refit` (270/270 rows in all), and for the tuning seeds on val
  against `e8b_tune` (81/81).
- **Check 2** (dense test equals E8a and E7a at every lambda, final seeds): 120/120 against E8a and 120/120 against
  E7a (10/10 in each of the 12 (task, lambda) cells). Extra: dense val equals E8a in 120/120 final and 36/36 tuning
  nets.
- **Check 3** (bytes): 119/119 unit tests pass, on hand-computed cases. Examples: digits10, beta 0.05, all-bytes,
  `seed-q` leaves 4224 - 8 - 1320 - 6 = 2890 bytes for factors (`W-q`: 2898); digits10 `seed-q` with rank 1 in
  every layer at 4 bits costs 405 + 8 + 1320 + 6 = 1739 bytes all-bytes and 413 weights-only; planted `small` at
  width 12 costs 3312 + 244 = 3556 bytes all-bytes (> 3545, so the width is 11). The weights-accounting widths equal
  E7b's at every beta. All 8424 arm rows fit their budget (max bytes - budget = 0); all 72 rival picks fit.
- **Check 4** (`small` at lambda 0 reproduces E7b, weights accounting): for E7b's picked `small-dense` and
  `small-dense-q8` configuration of each task at beta 0.05, val and test equal E7b's final rows in 10/10 seeds
  each (60/60 rows). Extra: every tuning row at lambda 0 whose (task, kind, width, lr, steps, seed) exists in E7b
  has the same val (486/486).
- Nesting with decay on: the 2000-step evaluation of an 8000-step run equals a separate 2000-step run (planted, seed
  100, width 12, lr 0.03, lambda 1e-2), fp32 and int8.
- Pick audit: picks recomputed from the tuning rows equal the recorded pick rows (108/108 compression, 72/72 rival).
  Ties are decided on integer counts of correct val answers, so float rounding cannot break a tie (deviation D1).

## 3. Pre-registered hypotheses (all-bytes accounting, beta 0.05, test, final seeds 0-9)

### HE9 (primary): best compression pipeline - best small rival. Prediction: WORKS on digits10, FAILS on planted and global.

| task | compression pick (val) | test | rival pick (val) | test | difference | mark | prediction met |
|---|---|---|---|---|---|---|---|
| digits10 | (lambda 1e-2, `W-q`, b 4) | 0.969 | `small-q8` w 20, lr 0.01, 4000 steps, lambda 1e-2 | 0.967 | +0.2 [-0.5, +0.9] 5/10 | **UNCLEAR** | no |
| planted | (lambda 0, `seed-q`, b 4) | 0.861 | `small` w 11, lr 0.01, 8000 steps, lambda 0 | 0.913 | -5.2 [-6.6, -3.8] 0/10 | **FAILS, HURTS** | yes |
| global | (lambda 0, `W-q`, b 8) | 0.910 | `small` w 11, lr 0.03, 8000 steps, lambda 0 | 0.923 | -1.2 [-2.3, -0.3] 2/10 | **FAILS, HURTS** | yes |

- **HE9: UNCLEAR on digits10, FAILS (and HURTS) on planted and global.** The digits10 prediction was not met.
- Near ties on digits10 (both picks):
  - The compression pick ties exactly on val with (lambda 1e-2, `seedA-q`, b 4): both have 1047 correct answers.
    The tie went to `W-q` because it stores 8 fewer bytes (mean 4194 vs 4202 bytes on the tuning seeds). With the
    runner-up: +0.1 [-0.5, +0.9] 4/10, UNCLEAR.
  - The rival pick is one val answer above (`small-q8` w 20, lr 0.01, 2000 steps, lambda 1e-2). With that
    runner-up: +0.0 [-0.8, +0.8] 7/10, UNCLEAR.

  So the digits10 mark does not depend on either tie.
- The rivals leave bytes unused in this accounting: width 11 uses 3084 of 3545 bytes on planted and global
  (width 12 would need 3556), and still wins.

### HE10: best seed-using pipeline - best no-seed pipeline. Prediction: UNCLEAR on digits10, FAILS on planted and global.

| task | seed-using pick (val) | test | no-seed pick (val) | test | difference | mark | prediction met |
|---|---|---|---|---|---|---|---|
| digits10 | (lambda 1e-2, `seedA-q`, b 4) | 0.969 | (lambda 1e-2, `W-q`, b 4) | 0.969 | -0.0 [-0.1, +0.0] 0/10 | **FAILS** | no |
| planted | (lambda 0, `seed-q`, b 4) | 0.861 | (lambda 0, `W-q`, b 4) | 0.849 | +1.2 [-1.0, +3.1] 7/10 | **UNCLEAR** | no |
| global | (lambda 0, `seed-q`, b 8) | 0.895 | (lambda 0, `W-q`, b 8) | 0.910 | -1.6 [-2.1, -0.9] 1/10 | **FAILS, HURTS** | yes |

- **HE10: FAILS on digits10, UNCLEAR on planted, FAILS (and HURTS) on global.** One of three predictions met.
- On digits10 both picks use decay 1e-2 and b 4, with the same ranks in 10/10 seeds (mean [14.2, 5.4, 5.3, 5.3, 5.3,
  7.0]). At a_T = 4.4e-6, a_T W_0 is negligible. So the seed-using pick is in effect `W-q` plus 8 seed bytes that add
  almost nothing.
- No near tie in any of the six HE10 picks at this cell.

### HE11: best small rival with the lambda search - best small rival at lambda 0. Prediction: UNCLEAR on every task.

| task | rival with lambda search (val) | test | rival at lambda 0 (val) | test | difference | mark | prediction met |
|---|---|---|---|---|---|---|---|
| digits10 | `small-q8` w 20, lr 0.01, 4000 steps, lambda 1e-2 | 0.967 | `small-q8` w 20, lr 0.03, 8000 steps | 0.952 | +1.6 [+0.8, +2.1] 9/10 | **WORKS** | no |
| planted | `small` w 11, lr 0.01, 8000 steps, lambda 0 | 0.913 | the same configuration | 0.913 | +0.0 [+0.0, +0.0] 0/10 | **FAILS** | no |
| global | `small` w 11, lr 0.03, 8000 steps, lambda 0 | 0.923 | the same configuration | 0.923 | +0.0 [+0.0, +0.0] 0/10 | **FAILS** | no |

- **HE11: WORKS on digits10, FAILS on planted and global.** No prediction met. On planted and global the decay
  search picked lambda 0, so both sides are the same configuration and the difference is exactly 0.
- Near ties on digits10: the lambda-search pick's runner-up (2000 steps) gives +1.7 [+1.1, +2.4] 9/10; the lambda-0
  pick's runner-up (2000 steps) gives +1.4 [+0.7, +2.0] 9/10. Both WORKS.

## 4. Secondary and exploratory results

### 4.1 HE9 and HE10 at the other cells (secondary, pre-registered); HE11 there (exploratory)

| accounting | beta | task | HE9 | HE10 | HE11 (exploratory) |
|---|---|---|---|---|---|
| all | 1/32 | digits10 | -18.2 [-21.7, -14.4] FAILS, HURTS | +6.7 [+0.6, +12.0] WORKS | +0.8 [-0.4, +1.8] UNCLEAR |
| all | 1/32 | planted | -6.6 [-8.6, -4.2] FAILS, HURTS | -0.0 [-0.0, +0.0] FAILS | -0.4 [-1.2, +0.4] FAILS |
| all | 1/32 | global | -2.9 [-3.7, -2.0] FAILS, HURTS | -0.6 [-1.5, +0.4] FAILS | -0.2 [-0.6, +0.3] FAILS |
| all | 0.1 | digits10 | +35.7 [+9.1, +62.7] WORKS (rival collapsed in 4/10 seeds) | +0.0 [+0.0, +0.0] FAILS | -33.6 [-60.4, -6.8] FAILS, HURTS |
| all | 0.1 | planted | -1.6 [-2.4, -0.8] FAILS, HURTS | -0.0 [-0.3, +0.3] FAILS | +0.0 FAILS (same pick) |
| all | 0.1 | global | -2.6 [-3.1, -2.0] FAILS, HURTS | +0.0 [-0.1, +0.2] FAILS | +0.4 [+0.1, +0.7] UNCLEAR |
| weights | 1/32 | digits10 | +0.0 [-0.4, +0.4] FAILS | +0.0 [+0.0, +0.1] FAILS | +1.7 [+1.2, +2.2] WORKS |
| weights | 1/32 | planted | -4.8 [-6.3, -3.3] FAILS, HURTS | +1.3 [-0.8, +3.2] UNCLEAR | +1.3 [+0.1, +2.8] WORKS |
| weights | 1/32 | global | -0.9 [-1.9, -0.1] FAILS, HURTS | -1.6 [-2.1, -0.9] FAILS, HURTS | +0.0 FAILS (same pick) |
| weights | 0.05 | digits10 | +0.5 [-0.2, +1.2] UNCLEAR | +0.1 [-0.2, +0.4] FAILS | +1.3 [+0.5, +2.1] WORKS |
| weights | 0.05 | planted | -1.7 [-3.0, -0.5] FAILS, HURTS | +0.6 [+0.2, +1.1] WORKS | +0.0 FAILS (same pick) |
| weights | 0.05 | global | -2.5 [-3.0, -2.0] FAILS, HURTS | -0.2 [-0.4, +0.0] FAILS | +0.0 FAILS (same pick) |
| weights | 0.1 | digits10 | +0.2 [-0.3, +0.6] UNCLEAR | -0.2 [-0.7, +0.1] FAILS | +1.8 [+1.6, +1.9] WORKS |
| weights | 0.1 | planted | -1.6 [-2.3, -0.8] FAILS, HURTS | -0.1 [-0.3, +0.2] FAILS | +0.0 FAILS (same pick) |
| weights | 0.1 | global | -2.7 [-3.1, -2.2] FAILS, HURTS | -0.0 [-0.2, +0.2] FAILS | +0.4 [+0.1, +0.7] UNCLEAR |

(The picks, test means and wins/n of every cell are in log section 4.1. The tallies below are printed in log
section 4.8.)

- **HE9 over all 18 cells.** Planted and global: FAILS, HURTS in 12/12. digits10: WORKS 1, UNCLEAR 3, FAILS 1,
  HURTS 1. The one WORKS (all-bytes, beta 0.1) comes from the rival's training failure: the val pick was
  `small-q8` at lr 0.1, which collapsed to chance in 4 of 10 final seeds (section 6).
- With every byte counted, the smallest budget is the worst case for compression: at beta 1/32 the 5 x 64 net's
  biases alone take 1320 of 2640 bytes on digits10, and the compression pick loses by 18.2 points.
- **HE10 over all 18 cells.** WORKS 2 (digits10 all-bytes 1/32: +6.7; planted weights 0.05: +0.6), UNCLEAR 2,
  FAILS 14 (2 of them HURTS, both on global). The seed never pays on global.
- **HE11 (exploratory) over all 18 cells.** The decay search picked lambda 0 in 7 cells (difference exactly 0). On
  digits10 it WORKS in 4 of 6 cells (+1.3 to +1.8); it HURTS at all-bytes 0.1, where the decay-searched pick is the
  collapsing lr-0.1 configuration.
- Near ties in these cells (runner-up readings, log section 4.1). The mark word changes in 4 cells when a near-tie
  runner-up replaces a pick:
  - HE9, weights 0.1, digits10: UNCLEAR (+0.2) becomes FAILS (-0.1).
  - HE10, weights 0.05, digits10: FAILS (+0.1) becomes UNCLEAR (+0.2).
  - HE11, weights 1/32, planted: WORKS (+1.3) becomes FAILS (+0.0) or UNCLEAR (+0.9), depending on which side is
    replaced.
  - HE11, weights 1/32, global: FAILS (same pick, +0.0) becomes WORKS (+0.5) or FAILS, HURTS (-0.5).

  No HE9 mark on planted or global depends on a near tie.

### 4.2 Picks per cell (secondary; val, tuning seeds)

Full table with runner-ups and gaps: log section 4.2. Summary over the 18 (accounting, beta, task) cells:
- Best compression pipeline: lambda 0 in 12 cells, 1e-2 in 4, 1e-3 in 2, 3e-2 in none. Decay is picked in 5 of 6
  digits10 cells, 1 of 6 planted cells (all-bytes 1/32), and no global cell.
- Arm of the best compression pipeline: `W-q` in 13 cells, `seed-q` in 4, `seedA-q` in 1. Bits: b 8 in 10, b 4 in 7,
  b 3 in 1.
- Best seed-using pipeline: `seed-q` at lambda 0 in 11 cells; `seedA-q` at lambda 1e-3 or 1e-2 in 7 (all on
  digits10, except planted all-bytes 1/32 and global all-bytes 1/32).
- Best small rival: `small-q8` with decay (1e-3 or 1e-2) in all 6 digits10 cells; fp32 `small` in all 12 planted
  and global cells (lambda 0 in 7, 1e-3 in 5). Steps at the grid maximum (8000) in 8 of 18; lr 0.01 with 8000 steps
  (the grid corner) in 3.
- Near ties: 12 of 108 compression picks and 17 of 72 rival picks (all listed with test differences in log
  section 4.7). On digits10 each near tie is a gap of at most one correct val answer.

### 4.3 Dense 5 x 64 net per lambda (secondary; final seeds)

| task | lambda 0 | 1e-3 | 1e-2 | 3e-2 |
|---|---|---|---|---|
| digits10 | 0.963 | 0.979 | 0.976 | 0.966 |
| planted | 0.882 | 0.884 | 0.843 | 0.668 (4/10 collapsed) |
| global | 0.887 | 0.881 | 0.756 (2/10 collapsed) | 0.499 (10/10 collapsed) |

Collapsed = test below chance + 0.10. These are the nets of E7a and E8a (check 2), with the same collapsed seeds.

### 4.4 Every pipeline at its own best configuration (secondary, descriptive; mean test)

All-bytes accounting (each arm at its own best (lambda, b); each rival kind at its own best (lr, steps, lambda)):

| task | beta | `W-q` | `seed-q` | `seedA-q` | `small` | `small-q8` | dense, lambda 0 |
|---|---|---|---|---|---|---|---|
| digits10 | 1/32 | 0.703 | 0.770 | 0.770 | 0.767 | 0.952 | 0.963 |
| digits10 | 0.05 | 0.969 | 0.947 | 0.969 | 0.942 | 0.967 | 0.963 |
| digits10 | 0.1 | 0.976 | 0.975 | 0.976 | 0.970 | 0.618 | 0.963 |
| planted | 1/32 | 0.823 | 0.793 | 0.823 | 0.889 | 0.902 | 0.882 |
| planted | 0.05 | 0.849 | 0.861 | 0.861 | 0.913 | 0.898 | 0.882 |
| planted | 0.1 | 0.884 | 0.884 | 0.884 | 0.900 | 0.889 | 0.882 |
| global | 1/32 | 0.893 | 0.865 | 0.887 | 0.922 | 0.915 | 0.887 |
| global | 0.05 | 0.910 | 0.895 | 0.895 | 0.923 | 0.646 | 0.887 |
| global | 0.1 | 0.890 | 0.890 | 0.890 | 0.915 | 0.910 | 0.887 |

The picked configurations, and the same table in the weights accounting, are in log section 4.4. Two `small-q8`
entries (digits10 0.1 and global 0.05, both lr 0.1) are low because of collapsed final seeds (section 6).

### 4.5 Exploratory: each arm at each lambda, all-bytes, beta 0.05 (best b on val; mean test)

| task | lambda | `W-q` | `seed-q` | `seedA-q` |
|---|---|---|---|---|
| digits10 | 0 | 0.850 | 0.947 | 0.947 |
| digits10 | 1e-3 | 0.947 | 0.915 | 0.961 |
| digits10 | 1e-2 | 0.969 | 0.679 | 0.969 |
| digits10 | 3e-2 | 0.961 | 0.518 | 0.961 |
| planted | 0 | 0.849 | 0.861 | 0.861 |
| planted | 1e-3 | 0.867 | 0.837 | 0.870 |
| planted | 1e-2 | 0.842 | 0.668 | 0.842 |
| global | 0 | 0.910 | 0.895 | 0.895 |
| global | 1e-3 | 0.890 | 0.864 | 0.890 |
| global | 1e-2 | 0.757 | 0.725 | 0.757 |

(At 3e-2, global is at chance for every arm. On planted, `seed-q` is at chance (0.511), while `W-q` and `seedA-q`
(0.669) equal the dense net (0.668, 4 of 10 seeds collapsed); log section 4.5.) This repeats E8a's pattern in the
all-bytes, b-bit setting: under decay, `seed-q` collapses, and `seedA-q` matches `W-q` where a_T is tiny and is
above it at 1e-3 on digits10 (0.961 vs 0.947). On digits10 `W-q` gains
11.9 points from decay 0 to 1e-2. The rival's mean val per lambda (tuning seeds only) is in log section 4.5.

### 4.6 Exploratory: against the dense net and against E8b

- All-bytes, beta 0.05, best compression minus the dense 5 x 64 net at lambda 0: digits10 +0.6 [+0.2, +1.1]; planted
  -2.1 [-3.3, -1.1]; global +2.3 [+1.6, +2.9]. Best rival minus the dense net: +0.5 [-0.3, +1.2]; +3.1 [+2.0, +4.2];
  +3.5 [+3.1, +3.9]. So on global the compressed net is above the uncompressed net it came from, and still below
  the rival.
- Weights accounting, beta 0.05, E9's best compression minus E8b's HE8 pick (lambda 0): digits10 +1.6 [+0.9, +2.3]
  8/10 (decay 1e-3 helps); planted +0.0 (the same configuration); global +0.2 [-0.0, +0.4].
- Global's compression pick looked better on the tuning seeds than on the final seeds. (lambda 0, `W-q`, b 8) had mean
  val 0.922 on tuning seeds 100-102, against 0.912 val and 0.910 test on the final seeds. The rival had 0.922 on the
  tuning seeds and 0.926 val on the final seeds. On the tuning seeds the two were 2 correct answers apart out of
  9000. This is an observation from the records; I did not test why.

### 4.7 Figure

`figures/e9_picked_vs_beta.png` (data in `figures/e9_picked_vs_beta.csv`). It shows the mean test (sd over 10 seeds)
of the best compression, best seed-using, best no-seed and best rival picks against beta, per task and accounting.

## 5. Costs of the picked configurations

Primary cell (all-bytes, beta 0.05; mean over final seeds; bytes in both accountings):

| task | pick | bytes all-bytes | bytes weights | budget | ranks (mean per layer) or width | steps |
|---|---|---|---|---|---|---|
| digits10 | (1e-2, `W-q`, b 4) | 4197.0 | 2871.0 | 4224 | 14.2, 5.4, 5.3, 5.3, 5.3, 7.0 | 4000 (base net) |
| digits10 | (1e-2, `seedA-q`, b 4) (seed-using) | 4205.0 | 2879.0 | 4224 | the same ranks | 4000 |
| digits10 | `small-q8` w 20 (3190 parameters) | 3960 | 3520 | 4224 | width 20 | 4000 |
| digits10 | `small-q8` w 20 at lambda 0 (HE11) | 3960 | 3520 | 4224 | width 20 | 8000 |
| planted | (0, `seed-q`, b 4) | 3527.4 | 2237.4 | 3545 | 11.8, 9.0, 6.8, 4.0, 2.4, 1.0 | 4000 |
| planted | (0, `W-q`, b 4) (no-seed) | 3529.0 | 2239.0 | 3545 | 13.0, 8.4, 6.6, 4.1, 2.4, 1.0 | 4000 |
| planted | `small` w 11 (771 parameters) | 3084 | 2860 | 3545 | width 11 | 8000 |
| global | (0, `W-q`, b 8) | 3499.0 | 2209.0 | 3545 | 4.0, 5.9, 3.1, 2.0, 2.0, 1.0 | 2000 |
| global | (0, `seed-q`, b 8) (seed-using) | 3463.0 | 2173.0 | 3545 | 5.0, 5.9, 2.1, 2.0, 2.0, 1.0 | 2000 |
| global | `small` w 11 (771 parameters) | 3084 | 2860 | 3545 | width 11 | 8000 |

Rival widths (largest equal width that fits; bytes used / budget):

| task | beta | `small` all | `small` weights | `small-q8` all | `small-q8` weights |
|---|---|---|---|---|---|
| digits10 | 1/32 | 6 (2512 / 2640) | 6 (2352) | 14 (2460) | 16 (2568) |
| digits10 | 0.05 | 9 (4180 / 4224) | 9 (3960) | 20 (3960) | 22 (4044) |
| digits10 | 0.1 | 15 (8380 / 8448) | 15 (8040) | 33 (8198) | 35 (8230) |
| planted, global | 1/32 | 8 (1860 / 2216) | 9 (2052) | 17 (2201) | 18 (2038) |
| planted, global | 0.05 | 11 (3084 / 3545) | 12 (3312) | 23 (3527) | 25 (3529) |
| planted, global | 0.1 | 18 (7060 / 7091) | 18 (6696) | 35 (7043) | 37 (6997) |

- Every picked configuration of every cell, with both byte counts, ranks or width, and steps: log section 5.
- Leftover budget of the arm rows: mean 29.7 bytes (all-bytes) and 29.8 (weights); max 90 and 128.
- Compute: 156 base nets (2.6 CPU-minutes of training); 8424 compression rows (median 0.003 s each); 1044 rival
  tuning runs of 8000 steps (24.1 CPU-minutes); 500 rival final trainings (7.9 CPU-minutes).
- No arm is fine-tuned after compression. The base nets train 4000 / 4000 / 2000 steps; the rival grid goes up to
  8000.

## 6. Divergences and failures

- Base nets: 0 of 156 non-finite. Collapsed final nets (as in E7a / E8a): planted lambda 3e-2 seeds 2, 6, 7, 9;
  global lambda 1e-2 seeds 0, 8; global lambda 3e-2 all 10. Collapsed tuning nets on val: 6 (planted 3e-2 seeds
  100 and 102; global 1e-2 seed 100; global 3e-2 seeds 100-102). They are kept. No pick uses a collapsing lambda.
- Rival tuning runs: 1 of 1044 non-finite (digits10, lr 0.1, lambda 0).
- Rival final rows: 0 of 520 non-finite. 9 collapsed (test below chance + 0.10), all kept:
  - digits10 `small-q8` w 33, lr 0.1, 2000 steps, lambda 1e-3 (the all-bytes beta 0.1 rival pick): seeds 0, 2, 5, 7
    (test 0.07-0.10);
  - global `small-q8` w 23, lr 0.1, 8000 steps, lambda 0 (the all-bytes 0.05 `small-q8` own pick, descriptive only):
    seeds 1, 4, 9;
  - global `small-q8` w 25, lr 0.1, 4000 steps, lambda 0 (E7b's pick, check 4): seed 8 (0.534, as in E7b);
  - digits10 `small` w 6, lr 0.03, 8000 steps, lambda 1e-2 (the all-bytes 1/32 `small` own pick): seed 6.
- Code errors: 0. Rows with an `error` field: 0.

## 7. Deviations from the SPEC, with reasons

- **D1. Tie test on counts.** The SPEC picks by "highest mean val". I compare the total number of correct val answers
  over the 3 tuning seeds. The val sets have equal size within a task, so equal counts mean equal means. Reason:
  E8b's pick audit found a float-rounding tie. Fixed in the code before any run.
- **D2. "Fewer bytes" in the tie rule** = mean stored bytes over the 3 tuning seeds, in the accounting used. Ranks,
  and so bytes, vary by seed. This decided one primary pick (HE9 digits10, section 3).
- **D3. Runner-up rule.** The runner-up is the next-ranked configuration that is not the same pipeline as the pick.
  `seedA-q` at lambda 0 is the same net as `seed-q` at lambda 0 (a_T = 1 exactly), so it is skipped as a runner-up.
  It stays one of the 36 configurations; the SPEC's order breaks its tie with `seed-q`.
- **D4. Decoder-wide numbers are not counted as bytes:** the bit width b, the rival's width, lambda and the recipe
  that gives a_T. Each is one number per net, like the network shape. `seedA-q` recomputes a_T from the recipe, as
  in E8a.
- **D5. Decay acts on all parameters, biases included**, in the base nets (E7a's `train_record_wd`) and in the rivals
  (torch SGD `weight_decay` on `model.parameters()`). The SPEC says "coupled L2 decay" without naming the parameters.
- **D6. Marks.** HURTS implies FAILS. I print "FAILS, HURTS" and judge predictions on the WORKS / FAILS / UNCLEAR word,
  as E8b did.
- **D7. Test reads.** Test was computed for every compression configuration on the final seeds (as in E8b), and for
  the rival runner-ups in near ties. Only picks enter the hypothesis tables. Runner-ups appear only in the near-tie
  lines and the descriptive tables. Rivals were trained on the final seeds only for picked configurations, near-tie
  runner-ups and the check-4 configurations (50 configurations).
- **D8. Shared rival runs.** One tuning run per (task, width, lr, lambda, seed) is evaluated at 2000, 4000 and 8000
  steps (E7b's nesting, checked here with decay on). It is evaluated both in fp32 and in int8. When a width serves
  both kinds, they share the run. This gives the same numbers as separate runs.
- **D9. Extras, labelled.** HE11 at the other 17 cells (exploratory). Check 1 at every beta, at b = 3 and on the
  tuning seeds. Check 4 for E7b's `small-dense-q8` picks too and on all coinciding tuning rows. Sections 4.5 and 4.6
  and the figure.
- **D10.** In the all-bytes accounting the rivals often leave many bytes unused (for example 461 bytes on planted
  and global at 0.05), because the width is a whole number and the SPEC fixes equal widths. I did not give them
  unequal widths. This choice favours the compression arms.

## 8. What I could not do, and what was cut

- Nothing was cut. All primary and secondary items were run. Wall clock about 20 minutes of runs (17:00:59 to 17:21:21).
- The test sets are not fresh. Final seeds 0-9 and their test sets were read in E6-E8. The lambda-0 rows reproduce
  E7b and E8b exactly (checks 1 and 4). So E9's test numbers are not new held-out evidence for these tasks.
- The rival's lr grid includes 0.1, which val picked twice although it collapses in some final seeds. The protocol
  does not allow re-picking after test, so those cells stand as recorded (one HE9 WORKS, one HE11 HURTS, both
  secondary or exploratory).
- Rival steps reach the grid maximum (8000) in 8 of 18 picks. A longer grid might help the rivals more (E7b's review
  found that planted's small-dense keeps improving up to 32000 steps). That would widen planted and global's losses,
  not close them.
- Not tested: why `W-q` at lambda 0 lands above the uncompressed net on global (+2.3, section 4.6). A regularising
  effect of the truncation is a hypothesis only. Also not tested: recovery tuning after compression (not in the
  SPEC), other architectures, a GPU or real models.

## Review notes added by the orchestrator (round 1, `verify/E9_r1/REVIEW.md`; no blocking issues)
The reviewer recomputed 669 numbers (0 mismatches), reran 2,011 of 2,011 sampled rows bit for bit and confirmed
every verdict. The orchestrator recomputed the three primary HE9 differences from the JSONL: digits10 +0.17
[-0.50, +0.89], planted -5.22 [-6.62, -3.80], global -1.24 [-2.27, -0.35], as reported. Notes (no verdict changed;
two wording fixes applied above in section 4.5 and section 8):
- **The rival is not under-tuned on lr or steps.** The primary digits10 rival sits at the lowest lr of the grid
  (0.01). The reviewer's probe on tuning seeds (val only) tried lr 0.003 and up to 16,000 steps at every lambda for
  small-q8 w20 and small w9: nothing beat the pick's 1,048 val answers (best outside the grid 1,043).
- **The search is asymmetric by design.** Compression has 36 configurations on base nets fixed at the recipe lr
  and steps; the rival has 72 and also searches lr and steps. The conclusion is about post-hoc compression of a
  recipe-trained 5 x 64 net. A finer decay grid (reviewer, exploratory) did not change HE9: digits10 at 5e-3
  +0.22 [-0.42, +0.89] UNCLEAR; planted at 3e-4 -6.0, still HURTS.
- **No verdict depends on the bias convention.** At beta 0.05 fp32 biases take 31% (digits10) and 36% (planted,
  global) of the compression arms' budget against 10% and 6% for the rivals; in the weights accounting, which
  counts biases on neither side, HE9 has the same mark words (digits10 UNCLEAR +0.5, planted and global HURTS).
- **The digits10 tie is robust**: replacing both near-tie picks with their runner-ups gives -0.03 [-0.83, +0.75],
  UNCLEAR.
- Section 4.1, last near-tie bullet: of the two readings, only side A changes the mark word (the other keeps
  FAILS); the count of 5 readings in 4 cells stands.
