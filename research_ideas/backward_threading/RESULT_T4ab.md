# RESULT T4ab: zero-shot loops with damping, averaging and a noise control (T4a); did the trained loop switch itself off? (T4b)

Group T4ab, 2026-12-24. Pre-registration: `SPEC_T4.md`, sections T4a and T4b. **Everything in T4 is exploratory.**
The T4 questions were chosen after T1-T3 had produced results. The hypotheses and marks were fixed in `SPEC_T4.md`
before any T4 run. Every number below is printed by `code/t4ab_analyze.py` (rerun:
`cd code && OMP_NUM_THREADS=1 ~/.venvs/orin/bin/python t4ab_analyze.py --figures`; saved output:
`logs/t4ab_analyze.log`), except exit codes and timings, which come from the logs named in section 1. CPU only,
Apple M5, shared with other sessions.

## Summary
- **HT9 (primary T4a).** The best zero-shot loop picked on val does not beat the untouched base on test. FAILS on
  all 8 (arch, task) cells. On planted and global the picked loop is slightly *worse* than the base on both archs
  (`mlp64` -0.52 and -0.81, `res64` -0.19 and -0.19 points; CI below 0). Prediction: FAILS or UNCLEAR on `mlp64` (held); UNCLEAR or a small WORKS on
  `res64` (not held: every `res64` mark is FAILS). Each of the 5 best-ranked candidates per cell also FAILS
  (40 of 40; exploratory check).
- **HT10.** Damping with eta = 0.25 hurts less than the plain loop (eta = 1) in 175 of 180 cells where the plain
  loop HURTS on `mlp64` (97.2%) and in 162 of 168 on `res64` (96.4%). Holds on both archs, as predicted.
  Damping reduces the damage; it does not remove it (eta = 0.25 still HURTS in 137 and 133 of those cells).
- **HT11.** `res64`: the plain loop hurts less than a random move of the same size in 156 of the 192 cells where
  either hurts (81.2%). Holds, as predicted. `mlp64`: 0 of 181 (no prediction). On `mlp64` the random move hurts
  *less* than the loop in 167 of the 181 cells (CI of loop minus noise below 0).
- **HT12.** After fine-tuning (T1), cutting the loop back to one pass changes test accuracy by -0.03 points on
  digits2 (`mlp` path) and +0.03 on digits10 (`add` path). FAILS with |mean| < 0.5 on both: the prediction held.
  The paths stayed close to their zero start (digits10 alpha = 0.0038 on average; digits2 |G2|_F = 0.026). The
  two `rep` picks (planted, global) are not marked: there cutting changes accuracy by -5.83 and -0.83 points.
- **HT13.** For the loops trained from scratch (T2), cutting the loop hurts on every task: +27.79, +64.44, +70.08
  and +2.19 points (planted, global, digits2, digits10), all WORKS, as predicted. Fresh seeds 10-19: all four
  WORKS again (+24.04, +67.74, +79.97, +2.08).
- **Built-in checks all passed.** T4a: eta = 1 equals T1's zero-shot accuracies in 3,840 of 3,840 (cell, seed)
  checks; all 104 loaded bases equal their T1 rows. T4b: all 120 rebuilt nets equal their recorded rows exactly;
  T = 1 equals the base's own forward bit for bit in 120 of 120.

## 0. Symbols and definitions
- Base net: `mlp64` (`common.MLP`, 5 hidden ReLU layers of width 64) or `res64` (`tcommon.ResMLP`, residual
  layers 2-5). Hidden layers are numbered 1..5; the output layer follows layer 5.
- Thread (i, j), i < j: the output of hidden layer j is fed back into the input of hidden layer i, and layers i..j
  run again. B = layers i..j as one map. u = the input of layer i (output of layers 1..i-1). T = number of passes;
  T = 1 is the plain net.
- z_t = the output of layer j after pass t. z_1 = B(u).
- c(u, z) = the feedback for the next pass: `rep` c = z; `add` c = u + alpha z; `lin` c = u + F z; `mlp`
  c = u + G2 relu(G1 z + c1) + c2. alpha is a scalar; F, G1, G2 are matrices; c1, c2 are bias vectors.
- T4a loops (no training; T1's zero-shot set: `rep` and `add` with alpha = 1, the 6 pairs 2 <= i < j <= 5,
  T in {2, 3, 4, 8}; one "cell" = (variant, pair, T)):
  - **damped**, step eta in {1, 0.5, 0.25, 0.1}: z_{t+1} = (1 - eta) z_t + eta B(c(u, z_t)) for t = 1..T-1;
    z_T goes on to layer j + 1. eta = 1 is T1's plain loop.
  - **avg**: run the plain loop and pass zbar = (1/T)(z_1 + ... + z_T) on.
  - **noise** (matched noise): z_noise = z_1 + |z_T - z_1| xi / |xi| per example, z_T from the plain loop,
    xi ~ N(0, I) (64 numbers per example). It moves z_1 by the same length as the loop does, in a random direction.
  - |v| = Euclidean norm of a vector, per example. "mean |z_t|" = mean over examples.
- d = a per-seed paired difference in accuracy points (100 x difference of accuracies). "mean [95% CI] w/n" =
  mean of d over n seeds, 95% percentile bootstrap CI (`common.paired_ci`, 10,000 resamples), w = seeds with d > 0.
- Marks (SPEC section 0): **WORKS** if mean >= +0.5 and CI lower > 0; **FAILS** if CI upper < +0.5; **UNCLEAR**
  otherwise. Drop = base test - looped test (points). A cell **HURTS** if its drop has mean >= 0.5 and CI lower > 0.
- T_train = the number of passes a net was trained with. "Cut" = T = 1.
- fp ratio (fixed-point ratio) = mean over test examples of |z_2 - z_1| / |z_1| (`t1_lib.fixed_point_ratio`).
- fb ratio (feedback ratio) = mean over test examples of |c(u, z_{t-1}) - u| / |u|: how much the feedback changes
  layer i's input in pass t. |F|_F = Frobenius norm of a matrix.
- MACs = multiply-accumulates of the linear maps per example. Training MACs = 3 x MACs x 64 x steps.
- Seeds: tuning 100-102 (val only); final 0-9 (test read for the tables); fresh 10-19.

## 1. Commands, code identities, exit statuses
All commands ran from `research_ideas/backward_threading/code` as
`OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python <script> ...`, at most 2 processes at a time.

| step | command | exit | code identity (in every row) | rows |
|---|---|---|---|---|
| T4a | `t4ab_zs.py <w> 2`, w = 0, 1 (2 processes) | 0, 0 (`logs/t4ab_zs_w0.log`, `_w1.log`) | a287ce12d18c142b | `results/t4ab_zs.jsonl`: 29,952 cell rows + 104 base rows |
| T4b | `t4ab_cut.py <w> 2`, w = 0, 1 | 0, 0 (`logs/t4ab_cut_w0.log`, `_w1.log`) | 7f925a43ac26d95b | `results/t4ab_cut.jsonl`: 120 |
| exploratory: direction of the loop's move | `t4ab_cos.py` | 0 (`logs/t4ab_cos.log`) | fc0320f1cbd704f8 | `results/t4ab_cos.jsonl`: 3,840 + 80 marker rows |
| HT13 on fresh seeds | `t4ab_fresh.py` | 0 (`logs/t4ab_fresh.log`) | da3a0eaa34ac2bc5 | `results/t4ab_fresh.jsonl`: 40 |
| exploratory: accuracy at T = 1..8 | `t4ab_curve.py` | 0 (`logs/t4ab_curve.log`) | 101f254b0bac5d30 | `results/t4ab_curve.jsonl`: 160 |
| analysis | `t4ab_analyze.py --figures > ../logs/t4ab_analyze.log` | 0 | - | - |

Every run log (`logs/t4ab_zs_w*.log`, `t4ab_cut_w*.log`, `t4ab_cos.log`, `t4ab_fresh.log`, `t4ab_curve.log`) ends with an `EXIT ... 0` line and `exit_code=0`; `logs/t4ab_analyze.log` ends with `EXIT analyze 0`. No row has an `error` field. Wall clock: T4a ran from
16:26:42 to 16:27:23, T4b from 16:28:49 to 16:29:24 (row timestamps); the whole T4ab compute took a few minutes.
Code identity = `common.code_identity` of `tcommon.py`, `t1_lib.py`, `common.py` and the script (T4b and later
scripts also `t2_lib.py`, `t2_run.py`, and `t4ab_cut.py` / `t4ab_zs.py` where imported). The frozen files are
unchanged (sha256 prefixes: `tcommon.py` 84db95a5999d1dd0, `test_tcommon.py` 123b878be714064d, `common.py`
e5efde1fa82dfc60, the same as in `RESULT_T2.md`).

Files: scripts `code/t4ab_zs.py`, `t4ab_cut.py`, `t4ab_cos.py`, `t4ab_fresh.py`, `t4ab_curve.py`,
`t4ab_analyze.py`; per-cell table `results/t4ab_zs_cells.csv` (written by the analysis); weights of the 160 probed
nets in `results/t4ab_nets/` (11 MB, git-ignored); figure `figures/t4ab_zs_drop.png` with its data in
`figures/t4ab_zs_drop.csv`. Nothing was moved to `results/superseded/`.

## 2. Built-in checks and their outcomes (all must-pass checks passed)
T4a:
- Each loaded base equals its T1 base row (`results/t1_base.jsonl`): final seeds, val and test, 80 of 80; tuning
  seeds, val, 24 of 24 (T1 did not read test on tuning seeds).
- eta = 1 equals T1's recorded zero-shot accuracies (`results/t1_zs.jsonl`) exactly, val and test, for every
  cell and final seed: 3,840 of 3,840. The damped code uses the general formula (1 - eta) z_t + eta B(c(u, z_t)),
  so this also checks that it reduces to the plain loop at eta = 1.
- No cell had a non-finite output (0 of 29,952 rows). All 29,952 expected cell rows are present.

T4b:
- The configuration and recipe of each net were read from the recorded final rows and re-derived with the T1
  pick functions (`t1_lib.pick_config`, `pick_recipe`) and the T2 ones (`t2_run.stage1_pick`, `stage2_pick`, the
  repaired picks). They agree for all 120 nets.
- Rebuild check: 120 of 120 rebuilt nets equal their recorded rows exactly (T1: val, test, divergence flag, base
  val and step-0 val; T2: val, test, train accuracy, divergence flag). 80 of 80 T1 and 40 of 40 T2. No net had to
  be dropped.
- **How `tcommon.Looped` implements T = 1.** In `Looped.forward` the feedback c(u, z) is applied only before passes
  t >= 2. With T = 1 the net runs layers 1..5 once on x and the output layer; the path parameters (alpha, F, G1,
  G2) are never used. This is the same for all four variants. So T = 1 is the wrapped base's plain forward, with
  the base weights as they are after training (fine-tuned for `ft-loop`, frozen for `lo-loop`, trained from
  scratch for `sc-loop`). Checked: `looped(x, T=1)` is bit-equal to `looped.base(x)` on val and test for 120 of
  120 nets.
- For the 80 nets whose path starts at zero (T1 `add` with alpha0 = 0, `lin`, `mlp`; T2 `lin`, `mlp`), the looped
  net at T_train is bit-equal to its base before training: 80 of 80. (`rep` has no path; T2's `add` would start
  at alpha0 = 1, but no T2 pick is `add`.)
- The probe's test accuracy at T_train equals the recorded test accuracy: 120 of 120.

## 3. Pre-registered hypotheses (primary first)

### 3.1 HT9 (primary T4a): best zero-shot loop picked on val vs the untouched base
Pick per (arch, task) on val over the tuning-seed bases, among all 240 damped and averaged cells (2 variants x
6 pairs x 4 T x (4 eta + avg)). Score = mean over tuning seeds of (cell val - base val), computed exactly from
correct counts. Ties go to smaller T, then larger eta (avg ranked after eta = 0.1), then the earlier
(variant, pair) in T1's order. d = picked-cell test - base test, final seeds 0-9.

| arch | task | pick | val gain, tuning seeds (pts) | candidates tied at the best score | base test | picked test | d: mean [95% CI] w/n | verdict |
|---|---|---|---|---|---|---|---|---|
| mlp64 | planted | rep (3,4) T=4 eta=0.1 | +0.211 | 1 of 240 | 0.8820 | 0.8767 | -0.52 [-0.96, -0.10] 3/10 | **FAILS** |
| mlp64 | global | rep (2,5) T=2 eta=0.25 | +0.189 | 1 of 240 | 0.8873 | 0.8792 | -0.81 [-1.54, -0.31] 0/10 | **FAILS** |
| mlp64 | digits2 | add (3,4) T=2 eta=0.25 | +0.186 | 3 of 240 | 0.9656 | 0.9642 | -0.14 [-0.53, +0.28] 3/10 | **FAILS** |
| mlp64 | digits10 | rep (2,5) T=2 eta=0.1 | +0.279 | 2 of 240 | 0.9628 | 0.9636 | +0.08 [-0.28, +0.42] 6/10 | **FAILS** |
| res64 | planted | add (4,5) T=2 eta=0.1 | +0.056 | 1 of 240 | 0.8895 | 0.8876 | -0.19 [-0.31, -0.11] 0/10 | **FAILS** |
| res64 | global | add (3,4) T=2 eta=0.1 | -0.056 | 2 of 240 | 0.8671 | 0.8652 | -0.19 [-0.29, -0.11] 0/10 | **FAILS** |
| res64 | digits2 | add (2,3) T=2 eta=1 | +0.279 | 7 of 240 | 0.9694 | 0.9658 | -0.36 [-0.78, +0.06] 2/10 | **FAILS** |
| res64 | digits10 | rep (3,4) T=2 eta=0.1 | -0.279 | 5 of 240 | 0.9733 | 0.9731 | -0.03 [-0.14, +0.08] 2/10 | **FAILS** |

- Prediction: FAILS or UNCLEAR on `mlp64`; on `res64` at most a small gain (UNCLEAR, or WORKS below +1 point).
  `mlp64`: held (4 FAILS). `res64`: the marks are FAILS, not the predicted UNCLEAR or small WORKS. The picks gave
  no gain on either arch: on planted and global the picked loop is below the base with the CI below 0 (all four
  such cells), and on digits2 and digits10 the CI includes 0.
- The val gains of the picks are tiny: +0.21 points is about 6 of 3,000 val answers per seed on planted; on the
  digits tasks (359 val examples) one answer per seed is 0.28 points. On `res64` global and digits10 no loop
  cell reached the base on val (best score -0.056 and -0.279).
- 7 of the 8 picks have eta <= 0.25 and 7 of 8 have T = 2: the loops that change the net least.
- Near-tie check (exploratory, decided after the table; section 4.2): the 5 best-ranked candidates of each cell
  all FAIL too (40 of 40). The mark does not rest on the tie rule.

### 3.2 HT10: damped eta = 0.25 HURTS less than eta = 1 (cells where eta = 1 HURTS; final seeds, test)
Per cell, d = test(eta = 0.25) - test(eta = 1); "HURTS less" = d is marked WORKS. Counted per arch over the
4 tasks (4 x 48 = 192 cells). Holds if WORKS >= 75% of the cells where eta = 1 HURTS. Prediction: holds on both.

| arch | task | cells | eta=1 HURTS | d WORKS | d UNCLEAR | d FAILS | d CI lower > 0 (sensitivity) | eta=0.25 still HURTS |
|---|---|---|---|---|---|---|---|---|
| mlp64 | planted | 48 | 48 | 45 | 3 | 0 | 48 | 28 |
| mlp64 | global | 48 | 36 | 35 | 1 | 0 | 36 | 27 |
| mlp64 | digits2 | 48 | 48 | 47 | 1 | 0 | 47 | 34 |
| mlp64 | digits10 | 48 | 48 | 48 | 0 | 0 | 48 | 48 |
| **mlp64** | **all** | 192 | 180 | **175** | 5 | 0 | 179 | 137 |
| res64 | planted | 48 | 48 | 48 | 0 | 0 | 48 | 42 |
| res64 | global | 48 | 48 | 48 | 0 | 0 | 48 | 45 |
| res64 | digits2 | 48 | 25 | 21 | 4 | 0 | 24 | 11 |
| res64 | digits10 | 48 | 47 | 45 | 1 | 1 | 47 | 35 |
| **res64** | **all** | 192 | 168 | **162** | 5 | 1 | 167 | 133 |

- `mlp64`: 175 / 180 = 97.2%: **holds**. `res64`: 162 / 168 = 96.4%: **holds**. The prediction held on both.
- The one FAILS cell is `res64` digits10, `add` (2,3), T = 2: there eta = 0.25 still hurts less, but only by
  d = +0.25 [+0.06, +0.42] points (CI upper below +0.5); the plain loop's drop there is only 0.61 points.
- Damping does not make the loop harmless: in 137 of 180 (`mlp64`) and 133 of 168 (`res64`) of these cells eta =
  0.25 still HURTS. The cells are listed in the appendix (first letter of each entry).

### 3.3 HT11: the plain loop (eta = 1) HURTS less than matched noise (cells where either HURTS; final seeds, test)
Per cell, d = test(eta = 1) - test(noise); "the plain loop HURTS less" = d is marked WORKS. Counted per arch over
the 4 tasks. Holds if WORKS > 50% of the cells where either HURTS. Prediction: holds on `res64`; none on `mlp64`.

| arch | task | cells | either HURTS | eta=1 HURTS | noise HURTS | d WORKS | d UNCLEAR | d FAILS | noise hurts less (d CI upper < 0) |
|---|---|---|---|---|---|---|---|---|---|
| mlp64 | planted | 48 | 48 | 48 | 32 | 0 | 0 | 48 | 48 |
| mlp64 | global | 48 | 37 | 36 | 18 | 0 | 1 | 36 | 36 |
| mlp64 | digits2 | 48 | 48 | 48 | 43 | 0 | 6 | 42 | 42 |
| mlp64 | digits10 | 48 | 48 | 48 | 48 | 0 | 6 | 42 | 41 |
| **mlp64** | **all** | 192 | 181 | 180 | 141 | **0** | 13 | 168 | 167 |
| res64 | planted | 48 | 48 | 48 | 48 | 36 | 11 | 1 | 0 |
| res64 | global | 48 | 48 | 48 | 48 | 24 | 6 | 18 | 15 |
| res64 | digits2 | 48 | 48 | 25 | 48 | 48 | 0 | 0 | 0 |
| res64 | digits10 | 48 | 48 | 47 | 48 | 48 | 0 | 0 | 0 |
| **res64** | **all** | 192 | 192 | 168 | 192 | **156** | 17 | 19 | 15 |

- `res64`: 156 / 192 = 81.2%: **holds**, as predicted. All 36 exceptions are `rep` cells: 24 of 24 on global and
  12 of 24 on planted. Every `add` cell and every digits cell is WORKS (section 4.4 gives the per-variant counts).
- `mlp64`: 0 / 181: **does not hold** (no prediction was made). The opposite is true: in 167 of 181 cells the
  random move of the same length hurts less than the loop (CI of d below 0). On `mlp64` the loop's move is worse
  than a random move of the same size; on `res64` it is better.
- The cells are listed in the appendix (second letter of each entry).

### 3.4 HT12: in T1, cutting the loop changes accuracy by little (mlp64, `ft-loop` picks, final seeds, test)
d = test(T = 1) - test(T_train), paired over seeds. Marked only for picks with a path (`add`, `lin`, `mlp`).
Prediction: FAILS with |mean| < 0.5 (the loop was nearly switched off); counted as held only if both are true.

| task | pick | d: mean [95% CI] w/n | mark | \|mean\| < 0.5 | prediction held |
|---|---|---|---|---|---|
| planted | rep (2,3) T=2 | -5.83 [-7.91, -3.90] 0/10 | not marked (`rep`) | no | - |
| global | rep (2,3) T=3 | -0.83 [-2.55, +0.21] 5/10 | not marked (`rep`) | no | - |
| digits2 | mlp (4,5) T=2 | -0.03 [-0.11, +0.06] 1/10 | **FAILS** | yes | **yes** |
| digits10 | add (3,4) T=2 | +0.03 [+0.00, +0.08] 1/10 | **FAILS** | yes | **yes** |

- The two marked picks stayed near their zero start: their paths never grew (the digits bases already fit the
  training set, so the paths got almost no gradient; see the review notes at the end).
  digits10 `add`: alpha = 0.00375 on average (range -0.0033 to 0.0143). digits2 `mlp`: |G2|_F = 0.026 (from 0),
  while |G1|_F = 11.4 stayed at its random start. The feedback changes layer i's input by 0.9% (digits10) and
  2.2% (digits2) of |u| (fb ratio at pass 2), and the fp ratio is 0.005 and 0.042 (section 4.6).
- The `rep` picks cannot switch off. Their fine-tuned bases still work fairly well at T = 1 (planted 0.8395 vs
  0.8978 at T_train; global 0.8889 vs 0.8973). On global the fine-tuned `rep` net works at every odd T and is near
  chance at every even T (section 4.7).

### 3.5 HT13: in T2, cutting the loop hurts (mlp64, `sc-loop` picks, test)
d = test(T_train) - test(T = 1), paired over seeds. Prediction: WORKS on every task.

| task | pick | seeds 0-9: d mean [95% CI] w/n | mark | test T_train | test T=1 | fresh seeds 10-19: d mean [95% CI] w/n | mark |
|---|---|---|---|---|---|---|---|
| planted | mlp (1,2) T=4 | +27.79 [+23.61, +31.73] 10/10 | **WORKS** | 0.9055 | 0.6276 | +24.04 [+17.58, +28.81] 9/10 | **WORKS** |
| global | rep (3,5) T=2 | +64.44 [+51.51, +74.21] 10/10 | **WORKS** | 0.8935 | 0.2491 | +67.74 [+59.15, +74.72] 10/10 | **WORKS** |
| digits2 | rep (2,5) T=2 | +70.08 [+57.44, +79.97] 10/10 | **WORKS** | 0.9678 | 0.2669 | +79.97 [+65.58, +90.39] 10/10 | **WORKS** |
| digits10 | lin (1,3) T=2 | +2.19 [+1.39, +3.17] 10/10 | **WORKS** | 0.9647 | 0.9428 | +2.08 [+1.39, +2.83] 10/10 | **WORKS** |

- The prediction held on every task, on both seed sets. The from-scratch loops use their passes.
- On global and digits2 (both `rep`), one pass gives accuracy far *below* chance (0.25 and 0.27 on binary tasks):
  the single-pass net is anti-correlated with the label.
- digits10 is the exception in size: one pass of the `lin` loop already scores 0.9428; the loop adds 2.2 points.
- Fresh seeds (decided after HT13 was marked, following SPEC.md "what would change the conclusions"): planted and
  global rebuild T2's recorded fresh-seed runs (20 of 20 equal their rows). T2 had no fresh seeds for digits2 and
  digits10; those 20 nets are new runs of the same configuration and recipe. Planted seed 16 diverged at step 17
  (as in T2) and scores chance at every T, so its d is 0.

## 4. Secondary and exploratory items (labelled; not used for any verdict)

### 4.1 Secondary (descriptive): mean zero-shot drop by method, variant and T
Mean test drop in points (base - cell), over the 6 pairs and final seeds 0-9. The last column counts cells that
HURT (of 48). Full table in `logs/t4ab_analyze.log`; plot in `figures/t4ab_zs_drop.png`.

| arch | task | method | rep T=2 | rep T=8 | add T=2 | add T=8 | cells that HURT |
|---|---|---|---|---|---|---|---|
| mlp64 | planted | eta=1 / 0.5 / 0.25 / 0.1 | 37.9 / 6.4 / 0.6 / 0.0 | 38.1 / 37.5 / 29.6 / 6.5 | 2.8 / 0.4 / 0.1 / 0.0 | 2.3 / 1.6 / 1.2 / 0.4 | 48 / 39 / 28 / 12 |
| mlp64 | planted | avg / noise | 6.4 / 1.7 | 29.6 / 1.6 | 0.4 / 0.4 | 1.3 / 0.6 | 36 / 32 |
| mlp64 | global | eta=1 / 0.5 / 0.25 / 0.1 | 40.7 / 7.0 / 0.5 / 0.1 | 41.2 / 34.0 / 25.8 / 5.4 | 3.4 / 0.5 / 0.1 / 0.0 | 2.8 / 1.2 / 0.9 / 0.3 | 36 / 36 / 27 / 10 |
| mlp64 | global | avg / noise | 7.0 / 0.8 | 23.8 / 1.0 | 0.5 / 0.2 | 1.0 / 0.7 | 34 / 18 |
| mlp64 | digits2 | eta=1 / 0.5 / 0.25 / 0.1 | 51.6 / 9.8 / 0.2 / -0.1 | 49.3 / 43.3 / 38.0 / 9.0 | 14.2 / 3.2 / 0.2 / -0.1 | 37.3 / 26.8 / 15.4 / 3.6 | 48 / 46 / 34 / 12 |
| mlp64 | digits2 | avg / noise | 9.8 / 0.9 | 43.0 / 17.7 | 3.2 / 1.1 | 28.0 / 29.5 | 46 / 43 |
| mlp64 | digits10 | eta=1 / 0.5 / 0.25 / 0.1 | 85.2 / 34.6 / 1.9 / -0.0 | 86.8 / 85.1 / 80.1 / 37.7 | 43.9 / 14.1 / 1.5 / 0.0 | 81.1 / 74.0 / 57.4 / 21.8 | 48 / 48 / 48 / 31 |
| mlp64 | digits10 | avg / noise | 34.6 / 14.5 | 83.2 / 64.4 | 14.1 / 15.9 | 74.5 / 76.6 | 48 / 48 |
| res64 | planted | eta=1 / 0.5 / 0.25 / 0.1 | 3.1 / 1.0 / 0.3 / 0.1 | 22.1 / 13.4 / 6.2 / 1.7 | 3.2 / 1.7 / 0.8 / 0.3 | 22.0 / 14.0 / 8.0 / 3.0 | 48 / 48 / 42 / 24 |
| res64 | planted | avg / noise | 1.0 / 3.7 | 13.8 / 27.3 | 1.7 / 21.3 | 15.7 / 37.5 | 48 / 48 |
| res64 | global | eta=1 / 0.5 / 0.25 / 0.1 | 3.3 / 1.5 / 0.7 / 0.2 | 15.3 / 9.3 / 5.1 / 2.0 | 1.9 / 1.2 / 0.6 / 0.3 | 10.6 / 6.8 / 4.1 / 1.8 | 48 / 48 / 45 / 31 |
| res64 | global | avg / noise | 1.5 / 1.3 | 9.4 / 14.8 | 1.2 / 16.0 | 7.7 / 34.4 | 48 / 48 |
| res64 | digits2 | eta=1 / 0.5 / 0.25 / 0.1 | 0.2 / 0.1 / -0.0 / -0.0 | 7.1 / 3.2 / 1.2 / 0.4 | 0.1 / 0.0 / 0.0 / -0.0 | 4.9 / 2.1 / 0.9 / 0.3 | 25 / 20 / 11 / 3 |
| res64 | digits2 | avg / noise | 0.1 / 2.7 | 5.1 / 45.8 | 0.0 / 8.9 | 3.6 / 46.3 | 21 / 48 |
| res64 | digits10 | eta=1 / 0.5 / 0.25 / 0.1 | 2.0 / 0.8 / 0.3 / 0.1 | 75.4 / 58.3 / 29.0 / 4.1 | 0.8 / 0.4 / 0.2 / 0.1 | 67.9 / 43.9 / 17.6 / 2.5 | 47 / 43 / 35 / 17 |
| res64 | digits10 | avg / noise | 0.8 / 14.1 | 68.3 / 86.1 | 0.4 / 37.4 | 58.6 / 86.7 | 43 / 48 |

- A smaller step hurts less on average: the mean drop falls from eta = 1 to 0.5 to 0.25 to 0.1 in 63 of the 64
  (arch, task, variant, T) rows. The exception is `res64` digits2 `rep` T = 2, where all four values lie between
  -0.03 and +0.17 points. At T = 8 even eta = 0.1 HURTS in many cells.
- At T = 2, avg and eta = 0.5 are the same map: (z_1 + z_2) / 2 = 0.5 z_1 + 0.5 B(c(u, z_1)). Their test
  accuracies are equal in 960 of 960 (cell, seed) pairs. For T > 2, avg hurts less than eta = 0.5 on `mlp64` `rep`
  (for example planted T = 4: 19.2 vs 30.2 points) and about as much on `res64`.
- Matched noise is nearly flat in T on `mlp64` planted and global because the loop's move hardly grows with T
  there: |z_T - z_1| / |z_1| is 0.90-1.05 for `rep` and 0.41-0.68 for `add` at every T (measured,
  `logs/t4ab_analyze.log`). On the digits tasks and on `res64` the move grows with T, and so does the noise damage.

### 4.2 Exploratory: does HT9 rest on a near-tie? (decided after the HT9 table)
For each (arch, task), the 5 best-ranked candidates on val, each with its own d = cell test - base test (seeds
0-9). All 40 are FAILS. The largest mean among them is +0.17 [+0.00, +0.33] (`mlp64` digits2, `add` (4,5) T = 2
eta = 0.25, rank 5). Full list in `logs/t4ab_analyze.log`, section "HT9 sensitivity".

Also descriptive, with many comparisons and no verdict: no damped or averaged cell (0 of 240 per (arch, task),
1,920 in all) has a test gain over the base with mean >= +0.5 and CI lower > 0. The largest mean gain of any cell
is +0.33 [+0.06, +0.64] (`mlp64` digits2, `rep` (4,5) T = 4 eta = 0.1); this is the best of 240 cells chosen on
test, so it is optimistic.

### 4.3 |z_t|: does the loop explode? (final seeds, test)
Ratio |z_8| / |z_1| for the T = 8 cells, mean over seeds and the 6 pairs [max over pairs]. avg: |zbar| / |z_1|;
noise: |z_noise| / |z_1|.

| arch | task | variant | eta=1 | eta=0.25 | eta=0.1 | avg | noise | mean \|z_1\| |
|---|---|---|---|---|---|---|---|---|
| mlp64 | planted | rep | 0.30 [0.46] | 0.36 [0.44] | 0.59 [0.61] | 0.34 [0.44] | 1.39 [1.40] | 6.99 |
| mlp64 | planted | add | 1.03 [1.13] | 0.98 [1.07] | 0.96 [1.01] | 1.00 [1.09] | 1.14 [1.22] | 6.99 |
| mlp64 | global | rep | 0.53 [0.98] | 0.45 [0.60] | 0.63 [0.70] | 0.46 [0.56] | 1.48 [2.01] | 7.82 |
| mlp64 | global | add | 1.22 [2.13] | 0.98 [1.07] | 0.95 [1.01] | 1.05 [1.27] | 1.35 [2.44] | 7.82 |
| mlp64 | digits2 | rep | 22.64 [109.45] | 1.38 [2.55] | 1.00 [1.25] | 5.82 [23.38] | 22.45 [108.88] | 15.23 |
| mlp64 | digits2 | add | 35.80 [156.66] | 2.52 [3.92] | 1.46 [1.71] | 9.67 [33.92] | 35.28 [156.04] | 15.23 |
| mlp64 | digits10 | rep | 33.31 [91.71] | 1.79 [3.01] | 1.10 [1.41] | 8.81 [21.83] | 33.04 [91.24] | 24.27 |
| mlp64 | digits10 | add | 51.73 [135.09] | 3.03 [4.56] | 1.57 [1.88] | 13.89 [32.28] | 51.25 [134.57] | 24.27 |
| res64 | planted | rep | 3.99 [5.86] | 1.34 [1.49] | 1.12 [1.16] | 2.03 [2.59] | 3.74 [5.57] | 10.08 |
| res64 | planted | add | 16.18 [20.52] | 3.29 [3.53] | 1.84 [1.90] | 7.01 [8.24] | 15.45 [19.85] | 10.08 |
| res64 | global | rep | 3.07 [5.71] | 1.20 [1.33] | 1.07 [1.11] | 1.67 [2.38] | 2.90 [5.49] | 9.87 |
| res64 | global | add | 12.99 [18.02] | 3.07 [3.25] | 1.78 [1.83] | 5.99 [7.28] | 12.17 [17.25] | 9.87 |
| res64 | digits2 | rep | 1187.47 [5510.07] | 8.60 [23.64] | 2.30 [3.93] | 214.07 [948.86] | 1186.75 [5509.24] | 16.85 |
| res64 | digits2 | add | 1662.55 [7359.05] | 13.02 [31.83] | 3.24 [5.09] | 303.31 [1270.11] | 1661.80 [7358.22] | 16.85 |
| res64 | digits10 | rep | 379.37 [1404.70] | 5.79 [12.02] | 2.02 [2.90] | 76.73 [264.88] | 378.78 [1404.09] | 21.19 |
| res64 | digits10 | add | 593.91 [2052.96] | 9.52 [17.69] | 2.93 [3.97] | 121.72 [387.94] | 593.27 [2052.33] | 21.19 |

- On the digits tasks the plain loop's |z_t| grows about geometrically with t on both archs (for example `res64`
  digits2 `add`: 1, 3.11, 8.11, 21.07, ..., 1662.55 for t = 1..8). This is the explosion Jastrzebski et al. report.
  No output became non-finite. Damping slows the growth: at eta = 0.25 the largest mean |z_8| / |z_1| is 13.0
  (`res64` digits2 `add`), at eta = 0.1 it is 3.24.
- On `mlp64` planted and global, `rep` *shrinks* z (|z_8| = 0.30 and 0.53 of |z_1|) and `add` keeps its size.
- `res64` digits2 shows the largest growth yet the smallest damage at T <= 4 (eta = 1 drops 0.1-1.4 points;
  section 4.1). Large |z_t| alone does not predict damage here.

### 4.4 Exploratory: direction of the plain loop's move (`t4ab_cos.py`; decided after the HT11 table)
cos_move = mean over test examples of cos(z_T - z_1, z_1); par = mean of |cos_move| (the share of the move that
lies along z_1); cos_zT = mean of cos(z_T, z_1). Means over seeds 0-9, the 6 pairs and T in {2, 3, 4, 8}. For a
random move in 64 dimensions cos_move is near 0. The last column repeats the per-variant HT11 count.

| arch | task | variant | cos_move | par | cos_zT | HT11 WORKS / either HURTS |
|---|---|---|---|---|---|---|
| mlp64 | planted | rep | -0.870 | 0.873 | +0.329 | 0/24 |
| mlp64 | planted | add | -0.217 | 0.440 | +0.907 | 0/24 |
| mlp64 | global | rep | -0.782 | 0.800 | +0.421 | 0/24 |
| mlp64 | global | add | -0.246 | 0.526 | +0.904 | 0/13 |
| mlp64 | digits2 | rep | -0.035 | 0.371 | +0.594 | 0/24 |
| mlp64 | digits2 | add | +0.481 | 0.501 | +0.744 | 0/24 |
| mlp64 | digits10 | rep | +0.031 | 0.330 | +0.532 | 0/24 |
| mlp64 | digits10 | add | +0.434 | 0.447 | +0.677 | 0/24 |
| res64 | planted | rep | +0.348 | 0.348 | +0.850 | 12/24 |
| res64 | planted | add | +0.883 | 0.883 | +0.914 | 24/24 |
| res64 | global | rep | +0.270 | 0.270 | +0.905 | 0/24 |
| res64 | global | add | +0.940 | 0.940 | +0.956 | 24/24 |
| res64 | digits2 | rep | +0.771 | 0.771 | +0.843 | 24/24 |
| res64 | digits2 | add | +0.863 | 0.863 | +0.882 | 24/24 |
| res64 | digits10 | rep | +0.725 | 0.725 | +0.804 | 24/24 |
| res64 | digits10 | add | +0.836 | 0.836 | +0.854 | 24/24 |

- Measured: on `res64` the loop mostly lengthens z_1 (cos_move +0.27 to +0.94). Where the move is most aligned with
  z_1 (cos_move +0.72 or more; 6 groups), the loop beats noise in 24 of 24 cells of each group; in the two least aligned groups (planted and
  global `rep`, +0.35 and +0.27) it does so in 12 of 24 and 0 of 24.
- Hypothesis (not tested): a move along z_1 mostly rescales the layer-j state, which the later layers tolerate
  better than a sideways move of the same length. On `mlp64` this does not explain HT11: the `add` loop's z_T
  points nearly the same way as z_1 on planted and global (cos_zT +0.91 and +0.90), yet noise still hurts less
  there. No mechanism for the `mlp64` result was tested.
- Excluded example-cells (|z_1| = 0, or z_T = z_1 exactly): 382,141 of 39,091,200 (0.98%), almost all on
  `res64` global (355,676) and `res64` planted (26,112).

### 4.5 T4b: accuracy at T_train - 1, T_train + 1 and T_train + 3 (mean over seeds 0-9, test)
d(T) = test(T) - test(T_train), points.

| source | arm | task | config | T=1 (cut) | T_train-1 | T_train | T_train+1 | T_train+3 | d(T_train+1) | d(T_train+3) |
|---|---|---|---|---|---|---|---|---|---|---|
| T1 | ft-loop | planted | rep (2,3) T=2 | 0.8395 | (= T=1) | 0.8978 | 0.7351 | 0.5751 | -16.27 [-23.57, -9.53] 0/10 | -32.28 [-37.19, -26.85] 0/10 |
| T1 | ft-loop | global | rep (2,3) T=3 | 0.8889 | 0.5368 | 0.8973 | 0.5032 | 0.4947 | -39.41 [-52.30, -25.56] 0/10 | -40.25 [-54.32, -25.41] 0/10 |
| T1 | ft-loop | digits2 | mlp (4,5) T=2 | 0.9656 | (= T=1) | 0.9658 | 0.9653 | 0.9653 | -0.06 [-0.14, +0.00] 0/10 | -0.06 [-0.14, +0.00] 0/10 |
| T1 | ft-loop | digits10 | add (3,4) T=2 | 0.9628 | (= T=1) | 0.9625 | 0.9625 | 0.9625 | +0.00 [+0.00, +0.00] 0/10 | +0.00 [+0.00, +0.00] 0/10 |
| T1 | lo-loop | planted | mlp (1,2) T=2 | 0.8820 | (= T=1) | 0.8954 | 0.8881 | 0.8649 | -0.73 [-1.01, -0.52] 0/10 | -3.04 [-4.67, -1.74] 0/10 |
| T1 | lo-loop | global | lin (3,5) T=3 | 0.8873 | 0.8920 | 0.8935 | 0.8929 | 0.8929 | -0.06 [-0.12, -0.01] 2/10 | -0.06 [-0.11, -0.01] 2/10 |
| T1 | lo-loop | digits2 | add (2,5) T=2 | 0.9656 | (= T=1) | 0.9653 | 0.9653 | 0.9653 | +0.00 [+0.00, +0.00] 0/10 | +0.00 [+0.00, +0.00] 0/10 |
| T1 | lo-loop | digits10 | add (4,5) T=2 | 0.9628 | (= T=1) | 0.9619 | 0.9619 | 0.9619 | +0.00 [+0.00, +0.00] 0/10 | +0.00 [+0.00, +0.00] 0/10 |
| T2 | sc-loop | planted | mlp (1,2) T=4 | 0.6276 | 0.8909 | 0.9055 | 0.8955 | 0.8958 | -0.99 [-2.70, -0.08] 2/10 | -0.97 [-2.65, -0.07] 2/10 |
| T2 | sc-loop | global | rep (3,5) T=2 | 0.2491 | (= T=1) | 0.8935 | 0.4136 | 0.4202 | -47.99 [-62.64, -32.43] 1/10 | -47.33 [-58.06, -38.96] 0/10 |
| T2 | sc-loop | digits2 | rep (2,5) T=2 | 0.2669 | (= T=1) | 0.9678 | 0.2339 | 0.3086 | -73.39 [-87.08, -56.50] 0/10 | -65.92 [-82.31, -46.72] 0/10 |
| T2 | sc-loop | digits10 | lin (1,3) T=2 | 0.9428 | (= T=1) | 0.9647 | 0.9419 | 0.7197 | -2.28 [-4.67, -0.69] 1/10 | -24.50 [-32.86, -17.67] 0/10 |

- T_train - 1 where it differs from T = 1: T1 ft-loop global -36.05 [-46.19, -25.00] 0/10; T1 lo-loop global
  -0.15 [-0.29, -0.05] 1/10; T2 planted -1.46 [-3.42, -0.18] 2/10.
- No net gains from more passes than it was trained with. Nets whose path stayed near zero (T1 `add` and `mlp`
  picks on digits) sit at a fixed point: their accuracy is constant from T = 2 on (the three `add` nets) or from
  T = 3 on (the `mlp` net, which loses one test answer on each of 2 of the 10 seeds between T = 2 and 3). The `rep` nets and T2's
  digits10 `lin` loop fall sharply at T_train + 1 (overthinking in the sense of SPEC_T4 T4c; descriptive here).
- T1 `lo-loop` (base frozen, path trained), descriptive: cutting the loop gives d(T = 1) = -1.34 [-1.92, -0.83]
  0/10 (planted `mlp`), -0.62 [-0.84, -0.39] 1/10 (global `lin`), +0.03 [+0.00, +0.08] 1/10 (digits2 `add`),
  +0.08 [+0.00, +0.17] 3/10 (digits10 `add`). The cut net is the original base, so this d is minus the loop-only
  gain over the base. On planted and global the trained path is not switched off (|G2|_F 2.45, |F|_F 2.49).

### 4.6 T4b: path size and how much the feedback changes layer i's input (test; mean over seeds [min, max])

| source | arm | task | config | path size after training | at init | fp ratio | fb ratio, pass 2 | fb ratio, passes 2..T_train |
|---|---|---|---|---|---|---|---|---|
| T1 | ft-loop | planted | rep (2,3) T=2 | none (`rep`) | - | 1.01 [0.956, 1.05] | 1.13 [1.06, 1.17] | 1.13 |
| T1 | ft-loop | global | rep (2,3) T=3 | none (`rep`) | - | 1.16 [0.997, 1.32] | 1.45 [1.38, 1.53] | 1.39 |
| T1 | ft-loop | digits2 | mlp (4,5) T=2 | \|G1\|_F 11.4; \|G2\|_F 0.0262 [0.0241, 0.0289]; \|c1\| 2.8e-05; \|c2\| 0.00128 | \|G1\|_F 11.4; \|G2\|_F 0 | 0.0418 [0.0353, 0.0479] | 0.0224 [0.0189, 0.0272] | 0.0224 |
| T1 | ft-loop | digits10 | add (3,4) T=2 | alpha 0.00375 [-0.00333, 0.0143] | alpha 0 | 0.00542 [4.3e-05, 0.015] | 0.00948 [6.5e-05, 0.0255] | 0.00948 |
| T1 | lo-loop | planted | mlp (1,2) T=2 | \|G1\|_F 11.3; \|G2\|_F 2.45 [2.1, 2.85]; \|c1\| 0.364; \|c2\| 0.686 | \|G1\|_F 11.4; \|G2\|_F 0 | 0.626 [0.496, 0.811] | 0.231 [0.161, 0.297] | 0.231 |
| T1 | lo-loop | global | lin (3,5) T=3 | \|F\|_F 2.49 [2, 3.17] | 0 | 0.503 [0.306, 0.634] | 0.441 [0.368, 0.503] | 0.473 |
| T1 | lo-loop | digits2 | add (2,5) T=2 | alpha 0.00371 [-0.00629, 0.0136] | alpha 0 | 0.00782 [5.9e-06, 0.0227] | 0.0125 [1.2e-05, 0.0295] | 0.0125 |
| T1 | lo-loop | digits10 | add (4,5) T=2 | alpha 0.00426 [0.000342, 0.0101] | alpha 0 | 0.00477 [0.00035, 0.0116] | 0.00794 [0.00063, 0.0184] | 0.00794 |
| T2 | sc-loop | planted | mlp (1,2) T=4 | \|G1\|_F 11.9 [11.3, 15.9]; \|G2\|_F 6.4 [4.27, 13.6]; \|c1\| 1.22; \|c2\| 4.19 | \|G1\|_F 11.4; \|G2\|_F 0 | 0.843 [0.629, 1.17] | 0.45 [0.258, 0.718] | 0.398 |
| T2 | sc-loop | global | rep (3,5) T=2 | none (`rep`) | - | 1.04 [0.989, 1.08] | 1.23 [1.09, 1.43] | 1.23 |
| T2 | sc-loop | digits2 | rep (2,5) T=2 | none (`rep`) | - | 1.99 [1.72, 2.25] | 1.74 [1.61, 2.01] | 1.74 |
| T2 | sc-loop | digits10 | lin (1,3) T=2 | \|F\|_F 2.92 [2.47, 3.4] | 0 | 1.19 [1.04, 1.39] | 0.824 [0.737, 0.888] | 0.824 |

- Fine-tuning (T1 `ft-loop`) left the paths of the digits picks within 0.03 of zero (alpha at most 0.0143 in
  absolute value; |G2|_F at most 0.029); loop-only training on digits did the same (alpha 0.0037 and 0.0043 on
  average). In those four nets the feedback changes layer i's
  input by 0.8-2.2% of |u|. On planted and global, loop-only training grew real paths (fb ratio 0.23 and 0.44).
  From-scratch loops (T2) change layer i's input by 45-174% of |u| at pass 2.
- `rep` has no path; its "feedback ratio" is |z - u| / |u|, which is about 1 or more by construction.
- Per-pass change |z_{t+1} - z_t| / |z_t| (descriptive, `logs/t4ab_analyze.log`): it falls toward 0 for the
  path nets of T1 (digits: at most 0.042 for the first step and at most 0.002 after; lo-loop global: 0.503, 0.227,
  0.110, 0.074, 0.047) and for T2
  planted (0.843 down to 0.065); it stays near 1 or above for every `rep` net (for example T2 digits2: 1.987,
  1.439, 1.406, 1.451).

### 4.7 Exploratory: accuracy at every T = 1..8 (`t4ab_curve.py`; decided after the T4b table)
Mean test accuracy over seeds; the T_train column is in bold. The loaded weights reproduce the probe at T_train in
160 of 160 nets.

| source | arm | task | config | T=1 | T=2 | T=3 | T=4 | T=5 | T=6 | T=7 | T=8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | ft-loop | planted | rep (2,3) T=2 | 0.8395 | **0.8978** | 0.7351 | 0.6319 | 0.5751 | 0.5371 | 0.5180 | 0.5146 |
| T1 | ft-loop | global | rep (2,3) T=3 | 0.8889 | 0.5368 | **0.8973** | 0.5032 | 0.8818 | 0.4947 | 0.8482 | 0.4941 |
| T1 | ft-loop | digits2 | mlp (4,5) T=2 | 0.9656 | **0.9658** | 0.9653 | 0.9653 | 0.9653 | 0.9653 | 0.9653 | 0.9653 |
| T1 | ft-loop | digits10 | add (3,4) T=2 | 0.9628 | **0.9625** | 0.9625 | 0.9625 | 0.9625 | 0.9625 | 0.9625 | 0.9625 |
| T1 | lo-loop | planted | mlp (1,2) T=2 | 0.8820 | **0.8954** | 0.8881 | 0.8783 | 0.8649 | 0.8565 | 0.8511 | 0.8470 |
| T1 | lo-loop | global | lin (3,5) T=3 | 0.8873 | 0.8920 | **0.8935** | 0.8929 | 0.8932 | 0.8929 | 0.8933 | 0.8930 |
| T1 | lo-loop | digits2 | add (2,5) T=2 | 0.9656 | **0.9653** | 0.9653 | 0.9653 | 0.9653 | 0.9653 | 0.9653 | 0.9653 |
| T1 | lo-loop | digits10 | add (4,5) T=2 | 0.9628 | **0.9619** | 0.9619 | 0.9619 | 0.9619 | 0.9619 | 0.9619 | 0.9619 |
| T2 | sc-loop | planted | mlp (1,2) T=4 | 0.6276 | 0.8773 | 0.8909 | **0.9055** | 0.8955 | 0.9051 | 0.8958 | 0.9050 |
| T2 | sc-loop | global | rep (3,5) T=2 | 0.2491 | **0.8935** | 0.4136 | 0.6604 | 0.4202 | 0.6185 | 0.4625 | 0.5795 |
| T2 | sc-loop | digits2 | rep (2,5) T=2 | 0.2669 | **0.9678** | 0.2339 | 0.8306 | 0.3086 | 0.7356 | 0.2408 | 0.8008 |
| T2 | sc-loop | digits10 | lin (1,3) T=2 | 0.9428 | **0.9647** | 0.9419 | 0.8292 | 0.7197 | 0.6422 | 0.5961 | 0.5706 |
| T2, seeds 10-19 | sc-loop | planted | mlp (1,2) T=4 | 0.6237 | 0.8427 | 0.8596 | **0.8641** | 0.8523 | 0.8612 | 0.8602 | 0.8560 |
| T2, seeds 10-19 | sc-loop | global | rep (3,5) T=2 | 0.2134 | **0.8908** | 0.3494 | 0.6523 | 0.5017 | 0.5352 | 0.5079 | 0.5074 |
| T2, seeds 10-19 | sc-loop | digits2 | rep (2,5) T=2 | 0.1697 | **0.9694** | 0.1600 | 0.7506 | 0.2542 | 0.8283 | 0.1731 | 0.7603 |
| T2, seeds 10-19 | sc-loop | digits10 | lin (1,3) T=2 | 0.9392 | **0.9600** | 0.9486 | 0.9067 | 0.8222 | 0.7081 | 0.6261 | 0.5803 |

(The seeds 10-19 planted row includes the diverged seed 16, at chance for every T.)
- Measured: the `rep` loops depend on the parity of T. T1's fine-tuned global `rep` net (T_train = 3) scores
  0.85-0.90 at every odd T and 0.49-0.54 at every even T. T2's `rep` nets (T_train = 2), seeds 0-9: 0.23-0.46 at
  odd T and 0.58-0.83 at even T >= 4. Seeds 10-19: digits2 shows the same pattern (odd 0.16-0.25, even T >= 4
  0.75-0.83); on global the pattern fades to about 0.50-0.54 from T = 5 on. T2 planted `mlp` (T_train = 4),
  seeds 0-9, is slightly higher at even T (0.905) than at odd T (0.896) from T = 4 on; on seeds 10-19 this
  difference is not visible (0.852-0.864).
- Hypothesis (not tested): with `rep`, the block B maps its own output back into its input space, and training
  makes B o B (two passes) close to what the later layers expect, so one extra pass flips the state into the
  "other half" of a 2-cycle.

## 5. Parameters, MACs per example and training MACs
T4a (no training; training MACs 0). MACs per example = base + (T - 1) x block MACs. Damping, averaging and the
noise move are element-wise and are not counted; matched noise needs the loop's z_T, so it is listed at the loop's
cost.

| arch | task | base params | base MACs | rep params | add params | MACs at T = 2 / 3 / 4 / 8 (min-max over the 6 pairs) |
|---|---|---|---|---|---|---|
| mlp64 | planted | 18,049 | 17,728 | 18,049 | 18,050 | 25,920-34,112 / 34,112-50,496 / 42,304-66,880 / 75,072-132,416 |
| mlp64 | global | 18,049 | 17,728 | 18,049 | 18,050 | 25,920-34,112 / 34,112-50,496 / 42,304-66,880 / 75,072-132,416 |
| mlp64 | digits2 | 20,865 | 20,544 | 20,865 | 20,866 | 28,736-36,928 / 36,928-53,312 / 45,120-69,696 / 77,888-135,232 |
| mlp64 | digits10 | 21,450 | 21,120 | 21,450 | 21,451 | 29,312-37,504 / 37,504-53,888 / 45,696-70,272 / 78,464-135,808 |
| res64 | (same four tasks) | as mlp64 | as mlp64 | as mlp64 | as mlp64 | as mlp64 |

The base nets' own training cost is in `RESULT_T1.md` section 5 (mlp64 planted 1.36e10, global 6.81e9, digits2
7.89e9, digits10 1.62e10 training MACs).

T4b (the rebuilt nets; training MACs of the recorded run = 3 x MACs at T_train x 64 x steps; for T1 this is the
fine-tuning or loop-only training only).

| source | arm | task | config | params | path params | trainable | MACs at T_train | MACs at T=1 | lr / steps | training MACs |
|---|---|---|---|---|---|---|---|---|---|---|
| T1 | ft-loop | planted | rep (2,3) T=2 | 18,049 | 0 | 18,049 | 25,920 | 17,728 | 0.003 / 1000 | 4.98e+09 |
| T1 | ft-loop | global | rep (2,3) T=3 | 18,049 | 0 | 18,049 | 34,112 | 17,728 | 0.003 / 2000 | 1.31e+10 |
| T1 | ft-loop | digits2 | mlp (4,5) T=2 | 29,185 | 8,320 | 29,185 | 36,928 | 20,544 | 0.01 / 1000 | 7.09e+09 |
| T1 | ft-loop | digits10 | add (3,4) T=2 | 21,451 | 1 | 21,451 | 29,312 | 21,120 | 0.03 / 1000 | 5.63e+09 |
| T1 | lo-loop | planted | mlp (1,2) T=2 | 23,509 | 5,460 | 5,460 | 28,480 | 17,728 | 0.01 / 2000 | 1.09e+10 |
| T1 | lo-loop | global | lin (3,5) T=3 | 22,145 | 4,096 | 4,096 | 50,496 | 17,728 | 0.03 / 1000 | 9.7e+09 |
| T1 | lo-loop | digits2 | add (2,5) T=2 | 20,866 | 1 | 1 | 36,928 | 20,544 | 0.01 / 1000 | 7.09e+09 |
| T1 | lo-loop | digits10 | add (4,5) T=2 | 21,451 | 1 | 1 | 29,312 | 21,120 | 0.03 / 1000 | 5.63e+09 |
| T2 | sc-loop | planted | mlp (1,2) T=4 | 23,509 | 5,460 | 23,509 | 49,984 | 17,728 | 0.03 / 4000 | 3.84e+10 |
| T2 | sc-loop | global | rep (3,5) T=2 | 18,049 | 0 | 18,049 | 30,016 | 17,728 | 0.1 / 2000 | 1.15e+10 |
| T2 | sc-loop | digits2 | rep (2,5) T=2 | 20,865 | 0 | 20,865 | 36,928 | 20,544 | 0.03 / 2000 | 1.42e+10 |
| T2 | sc-loop | digits10 | lin (1,3) T=2 | 25,546 | 4,096 | 25,546 | 37,504 | 21,120 | 0.03 / 4000 | 2.88e+10 |

The seeds 10-19 nets of section 3.5 have the same parameters, MACs and training MACs as the T2 rows above. Cutting a
loop (T = 1) costs the base's MACs.

## 6. Divergences and failures
- T4a: no cell had a non-finite output (0 of 29,952 rows; 0 diverged). No error rows.
- T4b: 0 of 120 rebuilt runs diverged (as recorded). Fresh seeds: 1 of 40 diverged, T2 planted seed 16 at step 17,
  exactly as T2 recorded it; it is scored at chance (0.5) at every T. No error rows in any file.
- Exclusions: fp ratio, 13 test examples with |z_1| = 0 over the 120 nets; fb ratio, 0 examples with |u| = 0;
  direction diagnostic, 0.98% of example-cells (section 4.4).

## 7. Deviations from the SPEC, with reasons
1. **Smoke test before the operationalisations were written.** A smoke test printed 16 T4a cells of planted seed 0
   (8 per arch) before the HT9-HT11 operationalisations (deviations 2-5) were written into
   `code/t4ab_analyze.py`. No other T4a or any T4b number had been seen. The operationalisations follow the SPEC's
   wording and section 0's marks.
2. **HT9 tie rule.** The SPEC orders ties by "larger eta" but gives avg no eta. I ranked avg after every eta
   (as if eta < 0.1). Ties are exact equality of the score, computed from correct counts as fractions (no float
   tolerance needed). Only `res64` digits2 had an exact tie that reached the eta rule (7 tied cells at T = 2,
   among them eta = 1, eta = 0.5 and two avg cells). Ranking avg before every eta there would pick `rep` (2,3)
   T = 2 avg instead, which is also FAILS (-0.19 [-0.53, +0.11]; section 4.2's list, rank 4).
3. **HT10 / HT11 counts.** "HURTS less, paired over seeds" = the per-cell paired difference is marked WORKS
   (mean >= +0.5, CI lower > 0). Counts are pooled over the 4 tasks per arch; per-task counts are shown too. A
   looser reading (CI lower > 0 alone) is given as a sensitivity for HT10 and does not change the verdict.
4. **HT12 "prediction held".** The SPEC writes "Prediction: FAILS (|mean| < 0.5)". I count it as held only if the
   standard mark is FAILS and |mean| < 0.5, because a large negative d would also be marked FAILS.
5. **Matched-noise generator.** `torch.Generator().manual_seed(110000 + seed)` is re-seeded for every cell, so all
   cells of a seed share the same xi; val is drawn first, then test from the same stream. The SPEC does not say
   whether xi is per cell or per set.
6. **Tuning seeds.** Base check on val only (T1 has no test rows for tuning seeds); |z_t| is recorded on val for
   tuning seeds and on test for final seeds. Test was not read on tuning seeds.
7. **|z_t| per cell.** Recorded for the iterate that is handed on (damped z_t); avg and noise rows carry the plain
   loop's z_t plus |zbar| or |z_noise|.
8. **Feedback ratio.** The SPEC does not say at which pass. I report pass 2 (c(u, z_1)) and the mean over passes
   2..T_train.
9. **MACs of damped, avg and noise.** Counted as the loop's MACs (element-wise operations are not counted, as
   everywhere in the T-series).
10. **Additions (labelled exploratory, decided after seeing results):** the HT9 near-tie check (4.2), the
    direction diagnostic (`t4ab_cos.py`, 4.4), the HT13 fresh-seed check (3.5; it follows SPEC.md's rule that a
    WORKS on the standard tasks is checked on seeds 10-19), and the T = 1..8 curves (`t4ab_curve.py`, 4.7). Also
    recorded beyond the SPEC: val accuracy at each probed T, initial path sizes, |c1| and |c2|, and per-pass changes.
11. For the HT13 fresh-seed check, digits2 and digits10 have no T2 fresh-seed nets, so I trained them with T2's
    code, configuration and recipe (new runs, no recorded row to compare). Planted and global are exact rebuilds.

## 8. What I could not do or did not do
- T4c and T4d (pointer chasing) belong to another group and are not covered here.
- Nothing was cut for time; all of T4a and T4b ran (compute took a few minutes).
- I did not test why matched noise hurts `mlp64` less than the loop does (section 4.4 gives a measured association
  on `res64` only), nor the 2-cycle hypothesis of section 4.7.
- HT9 can only test the published fixes at the sizes of this test bed; the digits val sets are small (359
  examples), so val picks there are decided by 1-3 answers per seed.
- I did not run the zero-shot fixes on `mlp32` (not in SPEC_T4).

## Appendix: cell lists for HT10 and HT11 (final seeds 0-9, test)
Each entry is "HT10 mark / HT11 mark" for that cell. W = WORKS, U = UNCLEAR, F = FAILS. "." = the cell is not in
that count (HT10 counts cells where eta = 1 HURTS; HT11 counts cells where eta = 1 or noise HURTS). The numbers
behind every entry are in `results/t4ab_zs_cells.csv`.

**mlp64 planted**

| (variant, pair) | T=2 | T=3 | T=4 | T=8 |
|---|---|---|---|---|
| rep (2,3) | W/F | W/F | W/F | W/F |
| rep (2,4) | W/F | W/F | W/F | W/F |
| rep (2,5) | W/F | W/F | W/F | W/F |
| rep (3,4) | W/F | W/F | W/F | W/F |
| rep (3,5) | W/F | W/F | W/F | W/F |
| rep (4,5) | W/F | W/F | W/F | W/F |
| add (2,3) | W/F | W/F | W/F | W/F |
| add (2,4) | W/F | W/F | W/F | W/F |
| add (2,5) | W/F | W/F | W/F | W/F |
| add (3,4) | W/F | W/F | W/F | W/F |
| add (3,5) | W/F | U/F | W/F | U/F |
| add (4,5) | W/F | U/F | W/F | W/F |

**mlp64 global**

| (variant, pair) | T=2 | T=3 | T=4 | T=8 |
|---|---|---|---|---|
| rep (2,3) | W/F | W/F | W/F | W/F |
| rep (2,4) | W/F | W/F | W/F | W/F |
| rep (2,5) | W/F | W/F | W/F | W/F |
| rep (3,4) | W/F | W/F | W/F | W/F |
| rep (3,5) | W/F | W/F | W/F | W/F |
| rep (4,5) | W/F | W/F | W/F | W/F |
| add (2,3) | W/F | W/F | W/F | W/F |
| add (2,4) | W/F | W/F | W/F | W/F |
| add (2,5) | W/F | U/F | W/F | W/F |
| add (3,4) | ./. | ./. | ./. | ./U |
| add (3,5) | ./. | ./. | ./. | ./. |
| add (4,5) | ./. | ./. | ./. | ./. |

**mlp64 digits2**

| (variant, pair) | T=2 | T=3 | T=4 | T=8 |
|---|---|---|---|---|
| rep (2,3) | W/F | W/F | W/F | W/F |
| rep (2,4) | W/F | W/F | W/F | W/F |
| rep (2,5) | W/F | W/F | W/F | U/U |
| rep (3,4) | W/F | W/F | W/F | W/F |
| rep (3,5) | W/F | W/F | W/F | W/F |
| rep (4,5) | W/F | W/F | W/F | W/F |
| add (2,3) | W/F | W/F | W/F | W/U |
| add (2,4) | W/F | W/F | W/F | W/F |
| add (2,5) | W/F | W/U | W/F | W/U |
| add (3,4) | W/F | W/F | W/F | W/U |
| add (3,5) | W/F | W/F | W/F | W/U |
| add (4,5) | W/F | W/F | W/F | W/F |

**mlp64 digits10**

| (variant, pair) | T=2 | T=3 | T=4 | T=8 |
|---|---|---|---|---|
| rep (2,3) | W/F | W/F | W/F | W/F |
| rep (2,4) | W/F | W/F | W/F | W/F |
| rep (2,5) | W/F | W/F | W/F | W/U |
| rep (3,4) | W/F | W/F | W/F | W/F |
| rep (3,5) | W/F | W/F | W/F | W/F |
| rep (4,5) | W/F | W/F | W/F | W/F |
| add (2,3) | W/F | W/F | W/F | W/F |
| add (2,4) | W/F | W/F | W/U | W/U |
| add (2,5) | W/F | W/F | W/F | W/U |
| add (3,4) | W/F | W/F | W/F | W/U |
| add (3,5) | W/F | W/F | W/F | W/U |
| add (4,5) | W/F | W/F | W/F | W/F |

**res64 planted**

| (variant, pair) | T=2 | T=3 | T=4 | T=8 |
|---|---|---|---|---|
| rep (2,3) | W/U | W/W | W/W | W/W |
| rep (2,4) | W/U | W/W | W/W | W/W |
| rep (2,5) | W/U | W/W | W/U | W/U |
| rep (3,4) | W/U | W/W | W/W | W/W |
| rep (3,5) | W/U | W/W | W/W | W/U |
| rep (4,5) | W/F | W/U | W/U | W/U |
| add (2,3) | W/W | W/W | W/W | W/W |
| add (2,4) | W/W | W/W | W/W | W/W |
| add (2,5) | W/W | W/W | W/W | W/W |
| add (3,4) | W/W | W/W | W/W | W/W |
| add (3,5) | W/W | W/W | W/W | W/W |
| add (4,5) | W/W | W/W | W/W | W/W |

**res64 global**

| (variant, pair) | T=2 | T=3 | T=4 | T=8 |
|---|---|---|---|---|
| rep (2,3) | W/F | W/F | W/F | W/F |
| rep (2,4) | W/F | W/F | W/F | W/U |
| rep (2,5) | W/F | W/F | W/U | W/U |
| rep (3,4) | W/F | W/F | W/F | W/U |
| rep (3,5) | W/F | W/F | W/F | W/U |
| rep (4,5) | W/F | W/F | W/F | W/U |
| add (2,3) | W/W | W/W | W/W | W/W |
| add (2,4) | W/W | W/W | W/W | W/W |
| add (2,5) | W/W | W/W | W/W | W/W |
| add (3,4) | W/W | W/W | W/W | W/W |
| add (3,5) | W/W | W/W | W/W | W/W |
| add (4,5) | W/W | W/W | W/W | W/W |

**res64 digits2**

| (variant, pair) | T=2 | T=3 | T=4 | T=8 |
|---|---|---|---|---|
| rep (2,3) | ./W | W/W | W/W | W/W |
| rep (2,4) | ./W | W/W | W/W | W/W |
| rep (2,5) | ./W | ./W | U/W | W/W |
| rep (3,4) | ./W | ./W | W/W | W/W |
| rep (3,5) | ./W | W/W | W/W | W/W |
| rep (4,5) | ./W | ./W | ./W | W/W |
| add (2,3) | ./W | U/W | W/W | W/W |
| add (2,4) | ./W | ./W | W/W | W/W |
| add (2,5) | ./W | U/W | U/W | W/W |
| add (3,4) | ./W | ./W | ./W | W/W |
| add (3,5) | ./W | ./W | ./W | W/W |
| add (4,5) | ./W | ./W | ./W | W/W |

**res64 digits10**

| (variant, pair) | T=2 | T=3 | T=4 | T=8 |
|---|---|---|---|---|
| rep (2,3) | W/W | W/W | W/W | W/W |
| rep (2,4) | W/W | W/W | W/W | W/W |
| rep (2,5) | W/W | W/W | W/W | W/W |
| rep (3,4) | W/W | W/W | W/W | W/W |
| rep (3,5) | W/W | W/W | W/W | W/W |
| rep (4,5) | W/W | W/W | W/W | W/W |
| add (2,3) | F/W | W/W | W/W | W/W |
| add (2,4) | W/W | W/W | W/W | W/W |
| add (2,5) | W/W | W/W | W/W | W/W |
| add (3,4) | ./W | W/W | W/W | W/W |
| add (3,5) | W/W | W/W | W/W | W/W |
| add (4,5) | U/W | W/W | W/W | W/W |

## Review notes added by the orchestrator (round 1, `verify/T4ab_r1/REVIEW.md`; no blocking issues)
The reviewer confirmed every verdict and reproduced the reruns. Notes that change how results should be read
(no verdict changed):
- **HT12: the T1 loops did not switch off; they never switched on.** On digits the bases already fit the training
  set before fine-tuning (train accuracy 1.0, loss 1.9e-5). The zero-initialised paths got gradients of about
  1e-4, and the base weights moved only 0.06% (digits2) and 0.13% (digits10), against 6.2% on planted and
  global. So "the loop switched itself off" should read "the loop path stayed at its zero start because there was
  nothing left to learn".
- **HT9 on res64**: the SPEC's prediction "(UNCLEAR, or a WORKS below +1 point)" is not met by FAILS if read
  literally; under the plain words "at most a small gain" FAILS is consistent. Both readings are stated here.
- **HT11 on res64 is pooled** (156/192 = 81.2%). Per task, global is exactly 24/48 = 50% (not more than half) and
  planted 36/48; the pooled result rests on the `add` cells (96/96) and the digits tasks. Fresh seeds 10-19
  (reviewer's 80 new bases, reproducing 16/16 final-seed bases bit for bit first): planted 28/48, global 25/48,
  pooled 146/190; HT9 FAILS 8/8; HT10 holds (mlp64 168/177, res64 164/165); HT11 mlp64 0/177.
- **res64's loop moves are non-negative by construction**: its states are sums of ReLU outputs, so each pass adds a
  non-negative vector, cos(z_T - z_1, z_1) >= 0 and |z_t| never decreases, whatever the weights. The cosine
  observation in section 4.4 is therefore partly structural.
- "No probed net gains from more passes than it was trained with" holds for every group mean; per net, 28 of 160
  nets score higher at some T > T_train, by at most 0.56 points.
- Smaller corrections: avg hurts more than eta = 0.5 in 20 of 24 res64 rows (not "about as much"); the T2
  digits10 `lin` loop's sharp drop is at T_train + 3 (-24.50), not T_train + 1 (-2.28); the 7 exact ties on res64
  digits2 are 5 at T = 2 and 2 at T = 3; `results/t4ab_nets/` is 14.9 MB.
