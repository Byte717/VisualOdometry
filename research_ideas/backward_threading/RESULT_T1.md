# RESULT T1: a loop added to a trained net (zero-shot, fine-tuned, loop-only)

Group T1, 2026-12-24. Pre-registration: `SPEC.md` section T1. Every number below is printed by
`code/t1_analyze.py` (its full output is saved in `logs/t1_analyze.log`). CPU only, Apple M5 shared with
other sessions.

## Summary
- **HT2 (primary)**: fine-tuning a trained `mlp64` with a loop does not beat plain fine-tuning. FAILS on
  all four tasks.
- **HT3**: training only a loop on a frozen net does not beat training only an adapter. FAILS on all four.
- **HT4**: a learned loop path does not beat an untrained one. FAILS on digits2, UNCLEAR on digits10, and
  untested on planted and global (the picked loop there was `rep`, so the control is the same model; see 3.3 and
  section 9).
  On planted and global the picked loop was `rep`, and then the SPEC's "untrained loop" control is the
  same model, so the difference is exactly 0 there.
- **HT1**: a loop added with no training damages the net. With `rep` the accuracy falls close to chance.
  `add` (alpha = 1) hurts little on planted and global and a lot on digits. The pre-registered parts of
  HT1 held on some tasks and not on others (table in section 3.4).
- Secondary: the loop also does not beat the adapter or the deeper (MAC-matched) control, and the HT2
  repeats on `mlp32` and `res64` FAIL on all four tasks. No comparison was marked WORKS, so no fresh-seed
  rerun was needed.

## 0. Symbols and arms
- Hidden layers 1..5. Thread (i, j), i < j: the output of hidden layer j is fed back into the input of
  hidden layer i, and layers i..j run again. T = number of passes (T = 1 is the plain net). u = the
  original input of layer i; z = the output of layer j from the previous pass. Variants: `rep` (layer i
  gets z), `add` (u + alpha z), `lin` (u + F z), `mlp` (u + G2 relu(G1 z + c1) + c2).
- acc = accuracy in [0, 1]. d = paired difference in accuracy points (100 x difference of test acc) on the
  same seed s (same data split, same base net, same fine-tuning minibatch stream `Batches(n, 64, 1000 + s)`).
- "mean [95% CI] wins/n": mean of d over the n = 10 final seeds; 95% percentile bootstrap CI over seeds
  (`common.paired_ci`, 10,000 resamples); wins = seeds with d > 0.
- Marks: WORKS if mean >= +0.5 and CI lower > 0; FAILS if CI upper < +0.5; UNCLEAR otherwise.
- Zero-shot drop = 100 x (base test acc - looped test acc). A cell HURTS if the mean drop >= 0.5 and the
  CI lower bound of the drop > 0.
- Fixed-point ratio = mean over test inputs of |z_2 - z_1| / |z_1| (Euclidean norms), with z_1 and z_2 the
  layer-j outputs after pass 1 and pass 2.
- MACs = multiply-accumulates of the linear maps per example. Training MACs = 3 x MACs x 64 x steps.
- Arms (all start from the same trained base of seed s):
  `ft-loop` = Looped(base, i, j, T, v) with a zero path (add: alpha0 = 0), all parameters trained;
  `ft-noloop` = the base, all parameters trained; `ft-adapter` = Adapted(base, j, kind), kind = the
  loop's variant (lin for a picked rep/add loop); `ft-deeper` = deepen(base, j, (T-1)(j-i+1+p)), p = 0, 0,
  1, 2 for rep, add, lin, mlp (MAC-matched for i >= 2); `ft-loop-random` = the picked lin/mlp loop with a
  random frozen path, base trained (for a picked rep/add loop: rep with the same i, j, T);
  `lo-loop` = base frozen, only the zero-initialised path trained; `lo-adapter` = base frozen, only an
  adapter trained.

## 1. Commands, code identities, exit statuses
All commands ran from `research_ideas/backward_threading/code` as
`OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python <script> ...`, at most 2 processes at a time.

| step | command | exit |
|---|---|---|
| shared tests | `test_tcommon.py` | 0, ALL PASS |
| base recipe grid | `t1_base.py tune <w> 2`, w = 0, 1 | 0, 0 |
| base picks | `t1_base.py pick` | 0 |
| primary pipeline | `./t1_pipeline.sh base_final zs s1_mlp64 s2_mlp64 final_mlp64` | first try: `base_final` exit 1 (KeyError in the skip check, before any training; no rows written); after the fix every phase exit 0, `PIPELINE DONE exit_code=0` |
| secondary pipeline | `./t1_pipeline.sh s1_mlp32 s1_res64 s2_mlp32 s2_res64 final_mlp32 final_res64 full_mlp64` (queued to start after the primary pipeline) | every phase exit 0, `PIPELINE DONE exit_code=0` |
| analysis | `t1_analyze.py --figures > ../logs/t1_analyze.log` | 0 |

`t1_pipeline.sh` runs each phase as 2 workers (`<script> <args> <w> 2`); every worker log in `logs/`
ends with `exit_code=0`.

Code identities (`common.code_identity` of tcommon.py, t1_lib.py, common.py and the script; stored in every
row): `t1_base.jsonl` 7f080f4113c50362 (183 rows: grid, picks) and b52d47519751a474 (120 rows: final
bases, after the one-line skip-check fix in `t1_base.py`); `t1_zs.jsonl` 9a11c64336fd4086 (10,680 rows);
`t1_s1`, `t1_s2`, `t1_final`, `t1_full` all 1af8eb9384887f93 (3,024, 792, 440 and 2,600 rows). No row has an
`error` field. No duplicate run keys. No fresh-seed rows (none needed).

Scripts: `t1_lib.py` (arms, training, selection), `t1_base.py`, `t1_zs.py`, `t1_run.py`,
`t1_pipeline.sh`, `t1_analyze.py`. Records: `results/t1_base.jsonl`, `t1_zs.jsonl`, `t1_s1.jsonl`,
`t1_s2.jsonl`, `t1_final.jsonl`, `t1_full.jsonl`; base weights in `results/t1_nets/` (git-ignored).
Derived tables: `results/t1_zs_table.csv`, `t1_full_table.csv`, `t1_costs.csv`. Figure:
`figures/t1_zs_drop.png` with its data in `figures/t1_zs_drop.csv`.

## 2. Built-in checks
- `test_tcommon.py`: ALL PASS.
- My `mlp64` bases for digits10, planted and global (E6a recipes, seeds 0-9) reproduce E6a's recorded
  val and test accuracy exactly: 30/30.
- Function preservation: in every run whose model starts from a zero path (ft-loop add/lin/mlp, lo-loop,
  adapters, ft-deeper, ft-noloop), the val accuracy at step 0 equals the base's: 5,748/5,748 runs.
- Determinism: every stage-2 run at lr 0.01 / 2000 steps equals its stage-1 run: 60/60. (No final pick was
  lr 0.01 / 2000, so the planned final-vs-full-table check had nothing to compare: 0/0.)
- Matching for the picked `mlp64` loops (all have i >= 2): ft-deeper has exactly the loop's MACs per
  example on all four tasks (planted 25,920; global 34,112; digits2 36,928; digits10 29,312). The adapter
  has the loop's new-parameter count only for the picked `mlp` loop (digits2: 8,320 both). For picked
  rep/add loops the adapter (lin, 4,096 new parameters) has more new parameters than the loop (rep 0,
  add 1); the SPEC prescribes this.

## 3. Pre-registered hypotheses (mlp64, final seeds 0-9, test accuracy)

Picks (tuning seeds 100-102, val only). Stage 1 at lr 0.01 / 2000 steps; stage 2 grid lr {0.003, 0.01,
0.03} x steps {1000, 2000}; ties to fewer MACs (stage 1) or fewer steps then smaller lr (stage 2).

| task | ft-loop pick (stage 1 mean val) | lr / steps: ft-loop, noloop, adapter, deeper, loop-random | lo-loop pick | lo-adapter pick | lr / steps: lo-loop, lo-adapter |
|---|---|---|---|---|---|
| planted | rep (2,3) T=2 (0.8941) | 0.003/1000 for all five | mlp (1,2) T=2 (0.9030) | j=2 mlp (0.9054) | 0.01/2000, 0.01/2000 |
| global | rep (2,3) T=3 (0.8942) | 0.003/2000, 0.003/1000, 0.003/1000, 0.003/1000, 0.003/2000 | lin (3,5) T=3 (0.8942) | j=2 lin (0.8936) | 0.03/1000, 0.01/1000 |
| digits2 | mlp (4,5) T=2 (0.9786) | 0.01/1000, 0.003/1000, 0.003/1000, 0.003/1000, 0.01/2000 | add (2,5) T=2 (0.9786) | j=2 lin (0.9777) | 0.01/1000, 0.003/1000 |
| digits10 | add (3,4) T=2 (0.9619) | 0.03/1000, 0.03/1000, 0.03/2000, 0.03/2000, 0.03/1000 | add (4,5) T=2 (0.9619) | j=3 lin (0.9619) | 0.03/1000, 0.03/1000 |

On digits2 and digits10 many stage-1 configurations tie in mean val (for example, the 5 best digits2
configurations all have 0.9786); the picks there were decided by the MAC tie rule.

### 3.1 HT2 (primary): ft-loop - ft-noloop. Prediction: FAILS or UNCLEAR.

| task | mean [95% CI] wins/n | verdict | acc ft-loop | acc ft-noloop |
|---|---|---|---|---|
| planted | +0.00 [-0.17, +0.17] 5/10 | FAILS | 0.8978 | 0.8978 |
| global | -0.56 [-0.76, -0.34] 1/10 | FAILS | 0.8973 | 0.9029 |
| digits2 | +0.03 [-0.06, +0.11] 2/10 | FAILS | 0.9658 | 0.9656 |
| digits10 | -0.06 [-0.14, +0.00] 0/10 | FAILS | 0.9625 | 0.9631 |

The prediction held. On global the loop is worse than plain fine-tuning (CI below 0).

### 3.2 HT3: lo-loop - lo-adapter (base frozen in both)

| task | mean [95% CI] wins/n | verdict | acc lo-loop | acc lo-adapter |
|---|---|---|---|---|
| planted | -0.09 [-0.22, +0.03] 4/10 | FAILS | 0.8954 | 0.8963 |
| global | -0.49 [-0.62, -0.36] 0/10 | FAILS | 0.8935 | 0.8984 |
| digits2 | -0.03 [-0.08, +0.00] 0/10 | FAILS | 0.9653 | 0.9656 |
| digits10 | -0.08 [-0.17, +0.00] 0/10 | FAILS | 0.9619 | 0.9628 |

### 3.3 HT4: ft-loop - ft-loop-random (does learning the loop matter?)

| task | mean [95% CI] wins/n | verdict | acc ft-loop | acc ft-loop-random | control model |
|---|---|---|---|---|---|
| planted | +0.00 [+0.00, +0.00] 0/10 | FAILS | 0.8978 | 0.8978 | rep (2,3) T=2 = the ft-loop model |
| global | +0.00 [+0.00, +0.00] 0/10 | FAILS | 0.8973 | 0.8973 | rep (2,3) T=3 = the ft-loop model |
| digits2 | -0.17 [-0.58, +0.19] 4/10 | FAILS | 0.9658 | 0.9675 | mlp (4,5) T=2, random frozen path |
| digits10 | +0.31 [-0.22, +0.81] 5/10 | UNCLEAR | 0.9625 | 0.9594 | rep (3,4) T=2 |

On planted and global the stage-1 pick was a `rep` loop. `rep` has no path, so the SPEC's control "rep
with the same pair" is the same model with the same stage-2 grid, and d = 0 on every seed. These two
FAILS say nothing about learned feedback; they follow from the definition. Where the control differs
(digits2, digits10), no benefit of a learned path was shown.

### 3.4 HT1: zero-shot loops (rep and add with alpha = 1; 6 pairs x T in {2, 3, 4, 8} = 48 cells per task)
Predictions: (a) at least 90% of cells HURT; (b) the drop grows with T: Spearman(T, drop) > 0 for most
pairs; (c) across pairs the drop rises with the fixed-point ratio: Spearman > 0.5 pooled per task;
(d) `res64` is hurt less than `mlp64` at the same (pair, T), paired over seeds.
Operationalisation (fixed before the HT1 numbers were looked at): (b) uses the 4 cell means (over seeds)
per (variant, pair), "most" = more than 6 of the 12; (c) pools the per-seed points of both variants and
all 6 pairs at T = 2 (n = 120), because the ratio compares pass 2 with pass 1 and does not depend on T;
the same on the 12 cell means is also shown.

| task | cells that HURT | (a) | mean drop, all 48 cells (pts) | (b) cells with Spearman(T, drop) > 0 | (b) | (c) Spearman(ratio, drop), n = 120 | (c) | same, 12 cell means |
|---|---|---|---|---|---|---|---|---|
| planted | 48/48 (100%) | held | 19.9 | 5/12 | not held | +0.89 | held | +0.87 |
| global | 36/48 (75%) | not held | 20.4 | 3/12 | not held | +0.90 | held | +0.77 |
| digits2 | 48/48 (100%) | held | 35.7 | 8/12 | held | +0.21 | not held | +0.24 |
| digits10 | 48/48 (100%) | held | 74.6 | 11/12 | held | +0.16 | not held | +0.03 |

(d) d = drop(mlp64) - drop(res64) per cell, paired over seeds (48 cells per task):

| task | res64 hurt less (CI lower > 0) | res64 hurt more (CI upper < 0) | unclear | mean d over cells (pts) |
|---|---|---|---|---|
| planted | 25 | 22 | 1 | +8.9 |
| global | 27 | 17 | 4 | +13.5 |
| digits2 | 48 | 0 | 0 | +33.8 |
| digits10 | 47 | 0 | 1 | +46.7 |

(d) held on digits2 and digits10. On planted and global it held only in about half the cells. In the
averages below, `res64` is hurt less than `mlp64` by `rep` loops and more by `add` loops at T >= 3.

Mean zero-shot drop (points) by variant and T, averaged over pairs and seeds:

| arch | task | rep T=2 | rep 3 | rep 4 | rep 8 | add T=2 | add 3 | add 4 | add 8 |
|---|---|---|---|---|---|---|---|---|---|
| mlp64 | planted | 37.9 | 35.8 | 38.5 | 38.1 | 2.8 | 1.5 | 2.3 | 2.3 |
| mlp64 | global | 40.7 | 31.6 | 39.6 | 41.2 | 3.4 | 1.4 | 2.7 | 2.8 |
| mlp64 | digits2 | 51.6 | 38.9 | 49.0 | 49.3 | 14.2 | 16.5 | 28.9 | 37.3 |
| mlp64 | digits10 | 85.2 | 82.7 | 86.4 | 86.8 | 43.9 | 59.5 | 71.5 | 81.1 |
| res64 | planted | 3.1 | 7.6 | 11.5 | 22.1 | 3.2 | 7.4 | 11.4 | 22.0 |
| res64 | global | 3.3 | 6.2 | 8.5 | 15.3 | 1.9 | 3.9 | 5.6 | 10.6 |
| res64 | digits2 | 0.2 | 0.7 | 1.4 | 7.1 | 0.1 | 0.4 | 0.9 | 4.9 |
| res64 | digits10 | 2.0 | 15.3 | 37.2 | 75.4 | 0.8 | 5.5 | 19.1 | 67.9 |

Base test accuracies (mean over seeds 0-9): mlp64 planted 0.8820, global 0.8873, digits2 0.9656,
digits10 0.9628; res64 0.8895, 0.8671, 0.9694, 0.9733. A `rep` drop of about 38 points on planted and
global therefore means accuracy near 0.5 (chance).
For `mlp64`, `rep` drops are flat in T (with a dip at T = 3); `add` drops grow with T on digits only.
For `res64`, every drop grows with T (12/12 cells on every task). See `figures/t1_zs_drop.png`.

## 4. Secondary items (labelled; not used for selection)

### 4.1 ft-loop - ft-adapter and ft-loop - ft-deeper (mlp64)

| task | ft-loop - ft-adapter | verdict | ft-loop - ft-deeper | verdict |
|---|---|---|---|---|
| planted | +0.14 [-0.05, +0.33] 7/10 | FAILS | +0.13 [-0.06, +0.32] 7/10 | FAILS |
| global | -0.47 [-0.68, -0.25] 1/10 | FAILS | -0.45 [-0.66, -0.23] 1/10 | FAILS |
| digits2 | +0.03 [-0.06, +0.11] 2/10 | FAILS | +0.03 [-0.06, +0.11] 2/10 | FAILS |
| digits10 | -0.08 [-0.17, +0.00] 0/10 | FAILS | -0.03 [-0.08, +0.00] 0/10 | FAILS |

### 4.2 HT2 repeated on mlp32 and res64 (full 64-configuration stage 1 on both; no restriction needed)

| arch | task | picked loop | mean [95% CI] wins/n | verdict |
|---|---|---|---|---|
| mlp32 | planted | mlp (1,5) T=3 | -0.16 [-0.41, +0.05] 3/10 | FAILS |
| mlp32 | global | add (3,5) T=2 | -0.02 [-0.06, +0.02] 5/10 | FAILS |
| mlp32 | digits2 | mlp (3,5) T=3 | +0.08 [+0.00, +0.19] 2/10 | FAILS |
| mlp32 | digits10 | lin (1,5) T=3 | -9.03 [-26.31, -0.25] 1/10 | FAILS |
| res64 | planted | mlp (1,5) T=3 | -0.31 [-0.53, -0.13] 2/10 | FAILS |
| res64 | global | rep (4,5) T=2 | -0.82 [-1.06, -0.59] 0/10 | FAILS |
| res64 | digits2 | mlp (1,2) T=2 | -0.03 [-0.17, +0.11] 2/10 | FAILS |
| res64 | digits10 | mlp (2,3) T=2 | +0.03 [-0.06, +0.11] 2/10 | FAILS |

mlp32 digits10: the loop run of seed 2 diverged (step 161, lr 0.03) and is scored as chance (0.1) per the
SPEC. Sensitivity only, not a verdict: without seed 2 the difference is -0.43 [-0.71, -0.15] 1/9.

### 4.3 All 64 ft-loop configurations on final seeds at lr 0.01 / 2000 steps (descriptive, mlp64)
d = ft-loop - ft-noloop, both at lr 0.01 / 2000 steps (the same recipe), test, final seeds 0-9. With 64
configurations per task, a few CIs exclude 0 by chance alone; these rows are descriptive and carry no
verdict. Per-configuration values: `results/t1_full_table.csv`.

| task | ft-noloop mean test | configs with CI lower > 0 | configs with CI upper < 0 | best configuration, d [CI] | worst configuration, d [CI] | diverged runs |
|---|---|---|---|---|---|---|
| planted | 0.8850 | 3 | 4 | lin (1,5) T=3, +0.41 [+0.03, +0.78] | lin (1,3) T=2, -0.80 [-1.69, -0.04] | 0 |
| global | 0.8960 | 0 | 49 | mlp (1,2) T=2, +0.16 [-0.19, +0.51] | lin (1,3) T=3, -31.83 [-39.58, -20.33] | 38 |
| digits2 | 0.9658 | 0 | 5 | rep (4,5) T=2, +0.19 [-0.17, +0.64] | rep (2,5) T=3, -9.86 [-23.92, -0.17] | 0 |
| digits10 | 0.9628 | 6 | 11 | lin (1,5) T=3, +0.28 [+0.14, +0.42] | rep (2,5) T=3, -52.33 [-77.58, -27.03] | 5 |

Mean d by variant (over its pairs and T), points:

| task | rep | add | lin | mlp |
|---|---|---|---|---|
| planted | -0.08 | -0.01 | -0.05 | -0.02 |
| global | -0.28 | -0.06 | -4.58 | -4.43 |
| digits2 | -0.90 | -0.02 | -0.01 | -0.06 |
| digits10 | -5.53 | -0.00 | +0.05 | +0.03 |

No configuration reaches +0.5 points on average. The largest gains are +0.41 (planted) and +0.28
(digits10). The large losses come from runs that diverged (global, lin/mlp with i = 1 at T = 3;
digits10, rep (2,5) T = 3) and from `rep` loops, which start from a damaged function.

### 4.4 Zero-shot lin and mlp with a random frozen path (descriptive; 10 pairs x T in {2, 3} = 40 cells)

| arch | planted | global | digits2 | digits10 |
|---|---|---|---|---|
| mlp64: cells that HURT / mean drop (pts) | 40/40, 10.7 | 34/40, 14.3 | 40/40, 29.9 | 40/40, 68.9 |
| mlp32 | 40/40, 19.6 | 40/40, 20.9 | 40/40, 31.9 | 40/40, 73.2 |
| res64 | 40/40, 27.5 | 40/40, 27.5 | 40/40, 31.7 | 40/40, 66.0 |

### 4.5 HT1 on mlp32 (same columns as 3.4)
mlp32: (a) 48/48 on all four tasks; (b) 9/12, 4/12, 11/12, 9/12 (planted, global, digits2, digits10);
(c) +0.82, +0.90, +0.26, +0.16. res64: (a) 48/48, 48/48, 25/48, 47/48; (b) 12/12 on all four;
(c) +0.20, -0.14, +0.02, -0.05.

## 5. Parameters, MACs per example, training MACs (picked configurations; final runs)
"new params" = parameters added to the base (loop path, adapter, or inserted layers). Training MACs are
for the fine-tuning only; the base's own training is listed below the table.

| arch | task | arm | configuration | params | trainable | new params | MACs/example | MACs vs base | lr / steps | training MACs |
|---|---|---|---|---|---|---|---|---|---|---|
| mlp64 | planted | ft-loop | v=rep i=2 j=3 T=2 | 18049 | 18049 | 0 | 25920 | 1.46x | 0.003 / 1000 | 4.98e+09 |
| mlp64 | planted | ft-noloop |  | 18049 | 18049 | 0 | 17728 | 1.00x | 0.003 / 1000 | 3.4e+09 |
| mlp64 | planted | ft-adapter | j=3 kind=lin | 22145 | 22145 | 4096 | 21824 | 1.23x | 0.003 / 1000 | 4.19e+09 |
| mlp64 | planted | ft-deeper | j=3 n_new=2 | 26369 | 26369 | 8320 | 25920 | 1.46x | 0.003 / 1000 | 4.98e+09 |
| mlp64 | planted | ft-loop-random | v=rep i=2 j=3 T=2 | 18049 | 18049 | 0 | 25920 | 1.46x | 0.003 / 1000 | 4.98e+09 |
| mlp64 | planted | lo-loop | v=mlp i=1 j=2 T=2 | 23509 | 5460 | 5460 | 28480 | 1.61x | 0.01 / 2000 | 1.09e+10 |
| mlp64 | planted | lo-adapter | j=2 kind=mlp | 26369 | 8320 | 8320 | 25920 | 1.46x | 0.01 / 2000 | 9.95e+09 |
| mlp64 | global | ft-loop | v=rep i=2 j=3 T=3 | 18049 | 18049 | 0 | 34112 | 1.92x | 0.003 / 2000 | 1.31e+10 |
| mlp64 | global | ft-noloop |  | 18049 | 18049 | 0 | 17728 | 1.00x | 0.003 / 1000 | 3.4e+09 |
| mlp64 | global | ft-adapter | j=3 kind=lin | 22145 | 22145 | 4096 | 21824 | 1.23x | 0.003 / 1000 | 4.19e+09 |
| mlp64 | global | ft-deeper | j=3 n_new=4 | 34689 | 34689 | 16640 | 34112 | 1.92x | 0.003 / 1000 | 6.55e+09 |
| mlp64 | global | ft-loop-random | v=rep i=2 j=3 T=3 | 18049 | 18049 | 0 | 34112 | 1.92x | 0.003 / 2000 | 1.31e+10 |
| mlp64 | global | lo-loop | v=lin i=3 j=5 T=3 | 22145 | 4096 | 4096 | 50496 | 2.85x | 0.03 / 1000 | 9.7e+09 |
| mlp64 | global | lo-adapter | j=2 kind=lin | 22145 | 4096 | 4096 | 21824 | 1.23x | 0.01 / 1000 | 4.19e+09 |
| mlp64 | digits2 | ft-loop | v=mlp i=4 j=5 T=2 | 29185 | 29185 | 8320 | 36928 | 1.80x | 0.01 / 1000 | 7.09e+09 |
| mlp64 | digits2 | ft-noloop |  | 20865 | 20865 | 0 | 20544 | 1.00x | 0.003 / 1000 | 3.94e+09 |
| mlp64 | digits2 | ft-adapter | j=5 kind=mlp | 29185 | 29185 | 8320 | 28736 | 1.40x | 0.003 / 1000 | 5.52e+09 |
| mlp64 | digits2 | ft-deeper | j=5 n_new=4 | 37505 | 37505 | 16640 | 36928 | 1.80x | 0.003 / 1000 | 7.09e+09 |
| mlp64 | digits2 | ft-loop-random | v=mlp i=4 j=5 T=2 | 29185 | 20865 | 8320 | 36928 | 1.80x | 0.01 / 2000 | 1.42e+10 |
| mlp64 | digits2 | lo-loop | v=add i=2 j=5 T=2 | 20866 | 1 | 1 | 36928 | 1.80x | 0.01 / 1000 | 7.09e+09 |
| mlp64 | digits2 | lo-adapter | j=2 kind=lin | 24961 | 4096 | 4096 | 24640 | 1.20x | 0.003 / 1000 | 4.73e+09 |
| mlp64 | digits10 | ft-loop | v=add i=3 j=4 T=2 | 21451 | 21451 | 1 | 29312 | 1.39x | 0.03 / 1000 | 5.63e+09 |
| mlp64 | digits10 | ft-noloop |  | 21450 | 21450 | 0 | 21120 | 1.00x | 0.03 / 1000 | 4.06e+09 |
| mlp64 | digits10 | ft-adapter | j=4 kind=lin | 25546 | 25546 | 4096 | 25216 | 1.19x | 0.03 / 2000 | 9.68e+09 |
| mlp64 | digits10 | ft-deeper | j=4 n_new=2 | 29770 | 29770 | 8320 | 29312 | 1.39x | 0.03 / 2000 | 1.13e+10 |
| mlp64 | digits10 | ft-loop-random | v=rep i=3 j=4 T=2 | 21450 | 21450 | 0 | 29312 | 1.39x | 0.03 / 1000 | 5.63e+09 |
| mlp64 | digits10 | lo-loop | v=add i=4 j=5 T=2 | 21451 | 1 | 1 | 29312 | 1.39x | 0.03 / 1000 | 5.63e+09 |
| mlp64 | digits10 | lo-adapter | j=3 kind=lin | 25546 | 4096 | 4096 | 25216 | 1.19x | 0.03 / 1000 | 4.84e+09 |
| mlp32 | planted | ft-loop | v=mlp i=1 j=5 T=3 | 6645 | 6645 | 1716 | 17568 | 3.68x | 0.003 / 2000 | 6.75e+09 |
| mlp32 | planted | ft-noloop |  | 4929 | 4929 | 0 | 4768 | 1.00x | 0.003 / 2000 | 1.83e+09 |
| mlp32 | global | ft-loop | v=add i=3 j=5 T=2 | 4930 | 4930 | 1 | 7840 | 1.64x | 0.003 / 1000 | 1.51e+09 |
| mlp32 | global | ft-noloop |  | 4929 | 4929 | 0 | 4768 | 1.00x | 0.003 / 1000 | 9.15e+08 |
| mlp32 | digits2 | ft-loop | v=mlp i=3 j=5 T=3 | 8449 | 8449 | 2112 | 16416 | 2.66x | 0.03 / 1000 | 3.15e+09 |
| mlp32 | digits2 | ft-noloop |  | 6337 | 6337 | 0 | 6176 | 1.00x | 0.003 / 1000 | 1.19e+09 |
| mlp32 | digits10 | ft-loop | v=lin i=1 j=5 T=3 | 8682 | 8682 | 2048 | 22848 | 3.53x | 0.03 / 2000 | 8.77e+09 |
| mlp32 | digits10 | ft-noloop |  | 6634 | 6634 | 0 | 6464 | 1.00x | 0.003 / 1000 | 1.24e+09 |
| res64 | planted | ft-loop | v=mlp i=1 j=5 T=3 | 23509 | 23509 | 5460 | 63808 | 3.60x | 0.003 / 2000 | 2.45e+10 |
| res64 | planted | ft-noloop |  | 18049 | 18049 | 0 | 17728 | 1.00x | 0.003 / 1000 | 3.4e+09 |
| res64 | global | ft-loop | v=rep i=4 j=5 T=2 | 18049 | 18049 | 0 | 25920 | 1.46x | 0.01 / 2000 | 9.95e+09 |
| res64 | global | ft-noloop |  | 18049 | 18049 | 0 | 17728 | 1.00x | 0.003 / 1000 | 3.4e+09 |
| res64 | digits2 | ft-loop | v=mlp i=1 j=2 T=2 | 29185 | 29185 | 8320 | 36928 | 1.80x | 0.03 / 1000 | 7.09e+09 |
| res64 | digits2 | ft-noloop |  | 20865 | 20865 | 0 | 20544 | 1.00x | 0.003 / 1000 | 3.94e+09 |
| res64 | digits10 | ft-loop | v=mlp i=2 j=3 T=2 | 29770 | 29770 | 8320 | 37504 | 1.78x | 0.03 / 1000 | 7.2e+09 |
| res64 | digits10 | ft-noloop |  | 21450 | 21450 | 0 | 21120 | 1.00x | 0.003 / 1000 | 4.06e+09 |

Base nets: mlp64 18,049 params / 17,728 MACs (planted, global), 20,865 / 20,544 (digits2), 21,450 /
21,120 (digits10); mlp32 4,929 / 4,768, 6,337 / 6,176, 6,634 / 6,464; res64 as mlp64. Base training MACs:
mlp64 planted 1.36e10, global 6.81e9, digits2 7.89e9, digits10 1.62e10.

Zero-shot loops: MACs = base + (T - 1) x (block + path). Example ranges (mlp64 planted): rep and add
25,920-132,416 MACs (18,049 and 18,050 params); lin 24,384-58,688 MACs (19,329-22,145 params); mlp
28,480-66,880 MACs (23,509-26,369 params). Per-configuration values are in `results/t1_zs.jsonl`.

Selection compute on the tuning seeds (stage 1 + stage 2, training MACs): mlp64 ft-loop 1.29e13 (840
runs) vs ft-noloop 4.0e11 (72 runs), ft-adapter 5.06e11, ft-deeper 6.55e11, ft-loop-random 6.55e11;
lo-loop 1.11e13 (696) vs lo-adapter 1.44e12 (168). The SPEC gives the loop a stage-1 search and the ft
controls only the stage-2 grid; this favours the loop, and the loop still did not win.

## 6. Divergences and failures
- No run has an error. No zero-shot output was non-finite (10,560 evaluations).
- Diverged runs (loss NaN or inf; scored as chance, 0.5 binary or 0.1 digits10, because predictions
  were non-finite): stage 1 mlp64 ft-loop 11/768 (global: lin/mlp with i = 1 at T = 3, 8 runs;
  digits10: rep (2,4) and (2,5) at T = 3, 3 runs); stage 1 mlp64 lo-loop 7/624 (global, lin/mlp with
  i = 1 at T = 3); stage 1 mlp32 ft-loop 3/768 (rep at T = 3: digits10 (2,4) and (2,5), digits2 (3,4)); stage 1
  res64 ft-loop 1/768 (global lin (1,4) T = 3); final mlp32 ft-loop 1/40
  (digits10 seed 2); full table (descriptive) mlp64 ft-loop 43/2,560 (global: lin/mlp with i = 1 at
  T = 3, 38 runs; digits10: rep (2,5) T = 3, 5 runs). Every other arm and stage: 0, including all
  controls and the ft-noloop reference of the full table.
- Base training: 3 of 210 runs diverged, all in the recipe grid at lr 0.1 (mlp32 digits10 seed 101,
  res64 planted seeds 100 and 102); none was picked.
- Fixed-point ratio: 464 input evaluations with |z_1| = 0 were excluded (all mlp64 global, out of
  880 rows x 20,000 test inputs); no ratio was non-finite.

## 7. Deviations from the SPEC, with reasons
1. `lo-adapter` stage 1 searches j in {2, 3, 4, 5} x kind in {lin, mlp} (8 configurations). The SPEC
   says only "j and kind picked the same way"; {2..5} are the j values a loop can use.
2. Loop-only configurations use T in {2, 3}, as for fine-tuning (52 configurations). The SPEC does not
   name T for T1.4.
3. HT1 (b) and (c) needed an operationalisation (section 3.4). It was written into the analysis script
   before the HT1 table was first printed.
4. Divergence: a non-finite loss sets `diverged`; the step is still taken, and training stops only once
   a parameter is non-finite. Accuracy is the measured one if every prediction on the set is finite,
   else chance. The SPEC does not say whether to stop.
5. Tie rules: stage 1 ties go to fewer MACs, then to the configuration key; stage 2 and base-recipe ties
   go to fewer steps, then the smaller lr. The SPEC says only "the cheaper configuration".
6. Addition: the full 64-configuration table also contains `ft-noloop` at lr 0.01 / 2000 steps, as its
   same-recipe reference (40 extra runs). Descriptive only.
7. Tuning-seed runs record val only; test was not computed for seeds 100-102.
8. `t1_base.py` was edited once (the skip check read a missing `seed` key in pick rows), so
   `t1_base.jsonl` has two code identities. The fix did not touch training.
9. Zero-shot was also run on mlp32 and res64 (final seeds), because HT1's prediction (d) needs res64.
   Random paths use `Looped(..., seed = s)`.

## 8. What I could not do or did not do
- No fresh-seed (10-19) rerun: no comparison was marked WORKS.
- No exploratory items. `LITERATURE.md` appeared during the work; only its headings were read, and
  nothing from it was used.
- Nothing was cut for time: every primary and secondary item ran (total wall-clock about 1 h 15 min).
- The digits tasks leave little room for any fine-tuning: plain fine-tuning moved the mean test accuracy
  from 0.9656 to 0.9656 (digits2) and from 0.9628 to 0.9631 (digits10). That limits what HT2-HT4 can show
  on digits. Why fine-tuning changes so little there was not tested.

## 9. Review notes added by the orchestrator (round 1, `verify/T1_r1/REVIEW.md`; no blocking issues)
The reviewer reproduced 475 of 475 rerun rows and 758 of 758 recomputed numbers, and confirmed every verdict. Notes
applied here (no verdict changed):
- **HT4 on planted and global is untested, not failed.** The picked loop was `rep`, so the SPEC's random-path
  control is the same model and d = 0 by construction. The summary now says so.
- **HT3 sensitivity.** Under the other reading of "j and kind picked the same way" (the adapter takes the lo-loop
  pick's j and kind: j = 5 `lin` on global, digits2 and digits10), the marks stay FAILS: global +0.32
  [+0.18, +0.45] 9/10, digits2 -0.06 [-0.14, +0.00], digits10 -0.08 [-0.17, +0.00]. On global the sign flips
  (builder's reading: -0.49).
- **HT1 (b) depends on how it is computed.** Spearman(T, drop) over the 40 per-seed points per (variant, pair)
  holds in 8, 9, 10 and 12 of 12 (planted, global, digits2, digits10), so (b) would hold on all four tasks. Over
  the 4 cell means (the builder's choice) it holds in 5, 3, 8 and 11. The builder's (c) uses per-seed points, so
  the two choices are not consistent. On planted and global, `rep` drops are near chance from T = 2 on (a floor),
  so "(b) not held" there says little.
- **HT1 (c) mostly compares `rep` with `add`.** On planted and global at T = 2, `rep` has ratio 1.00 / 1.01 and drop
  37.9 / 40.7 points, `add` ratio 0.45 / 0.45 and drop 2.8 / 3.4. Within one variant, Spearman(ratio, drop) is
  `rep` +0.67 / +0.59 and `add` +0.41 / +0.71; digits10 `add` alone is +0.62.
- **Ties.** 8 of 64 ft-loop configurations tie at the best val on digits2 and 10 of 64 on digits10 (lo-loop 10 and
  8; lo-adapter all 8 on digits2, 2 on digits10). The documented MAC and key tie rules decided the picks.
- **A limit that favours the loop.** The loop arms got a 64-configuration stage-1 search that the ft controls did
  not get, and fine-tuning barely moves the digits bases. Both make HT2-HT4 weak tests on digits; neither turned a
  loop result positive.
