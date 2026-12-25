# RESULT T2: looped nets trained from scratch vs plain nets (parameters, compute, capacity)

Group T2, 2026-12-24. Follows `SPEC.md` section T2. Every number below is printed by `code/t2_analyze.py`
(output kept in `logs/t2_analyze.log`) from the JSONL files `results/t2_*.jsonl`. This is the version after
review round 1 (`verify/T2_r1/REVIEW.md`). What changed is listed in the section "Repair after review round
1" at the end. The pre-repair analysis output is kept in `logs/t2_analyze_before_r1.log`.

## Symbols
- w: hidden width. `mlp64`: w = 64; `mlp32`: w = 32. Every base has 5 hidden layers (`common.MLP`).
- Configuration `v_ij_TT`: variant v (rep, add, lin, mlp), the output of hidden layer j fed back into the
  input of hidden layer i, T passes in total. Example: `mlp_12_T4` = mlp path from layer 2 back to layer 1,
  4 passes.
- p: number of layers on the backward path (rep and add 0, lin 1, mlp 2).
- Arms. `sc-loop`: fresh base wrapped in `tcommon.Looped` (add: alpha0 = 1; lin, mlp: zero path), trained
  from init. `sc-plain-same`: the 5 x w base. `sc-plain-param`: 5 + n_extra hidden layers of width w,
  n_extra = round(path parameters / (w^2 + w)). `sc-plain-flop`: for i >= 2, 5 + (T - 1)(j - i + 1 + p)
  hidden layers of width w (exactly MAC-matched); for i = 1, the number of width-w hidden layers whose MACs
  are closest to the loop's (ties to fewer MACs). `sc-plain-train`: `sc-plain-param` trained at the loop's
  lr for round(loop steps x MACs_loop / MACs_plain-param) steps.
- `plain-param+1` (exploratory, section 4f only): `sc-plain-param` with one more width-w hidden layer.
- MACs: multiply-accumulates per example of the linear maps. Training MACs = 3 x MACs x 64 x steps.
- d: per-seed paired difference, loop minus control, in accuracy points (100 x accuracy).
- "mean [lo, hi] w/n": mean of d, 95% percentile bootstrap CI over seeds (`common.paired_ci`, 10,000
  resamples, seed 0), w = number of seeds with d > 0, n = number of seed pairs.
- Marks (SPEC section 0): WORKS if mean >= +0.5 and lo > 0; FAILS if hi < +0.5; UNCLEAR otherwise.
- Diverged: the training loss became NaN or inf. Such a run is scored at chance (binary 0.5, digits10
  0.1). All 239 diverged rows had non-finite predictions, so all were scored at chance.
- Collapsed (my extra label, not a SPEC term): the loss stayed finite but the train accuracy at the last
  step of the run is below chance + 5 points. Collapses are not divergences and keep their measured
  accuracy. Failed = diverged or collapsed.
- v0 = the results before review round 1; r1 = after it.

## Main findings (each tested as pre-registered)
- HT5 (primary, mlp64, seeds 0-9): the loop beat the parameter-matched plain net on planted
  (+1.82 [+1.19, +2.47] 10/10, WORKS) and global (+0.62 [+0.18, +1.01] 9/10, WORKS). It did not on digits2
  (UNCLEAR) or digits10 (FAILS).
- On fresh seeds 10-19 neither WORKS mark held: planted -2.83 [-10.90, +1.76] 6/10 (UNCLEAR; one loop run
  diverged at step 17 and was scored at chance), global +0.19 [-0.13, +0.50] 6/10 (UNCLEAR).
- HT6 (loop vs FLOP-matched deeper untied net): WORKS on planted only (+2.55 [+1.53, +3.50] 9/10, against
  the MAC-closest 13 x 64 control), UNCLEAR on global, FAILS on digits2 and digits10. On fresh seeds planted
  is UNCLEAR (-2.76).
- HT6b (loop vs training-compute-matched plain net): WORKS on planted (+3.16) and global (+0.84). On fresh
  seeds global still WORKS (+0.66 [+0.10, +1.11] 9/10). Planted is UNCLEAR (-1.96).
- HT7 (capacity on random labels, mlp32): FAILS at N = 2000 (every arm memorised 100%) and at N = 4000
  (loop -3.44 [-4.94, -1.93] 2/10 train-accuracy points, worse than the plain net).
- Secondary (mlp32): with the SPEC's MAC-closest FLOP control (11 x 32), the loop beat it on digits10 on
  both seed sets (+2.89 [+1.92, +3.78] 10/10 and fresh +1.69 [+0.97, +2.36] 9/10, both WORKS). No other
  mlp32 WORKS on the standard tasks held on fresh seeds except global HT6 (driven by failed control runs)
  and global HT6b.
- At the plain net's base recipe, loops diverged often. In stage 1 (mlp64), 131 of 1,152 loop runs
  diverged: 5/384 at T = 2, 57/384 at T = 3 and 69/384 at T = 4. No plain net was run at these recipes in
  stage 1, so this is not a controlled comparison of trainability.
- Frontier (descriptive, base recipe, seeds 0-4): the picked planted loop sits above the plain frontier at
  all 3 base widths. At width 64 the margin is only +0.25 over a frontier chosen on test means, in practice
  a tie. The loops on the other 3 tasks sit below the plain frontier (9 of 12 loop points in total are
  below).

## 1. Commands, code identities, exit statuses
All commands ran from `research_ideas/backward_threading/code/` as
`OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python <script>`. Each pipeline phase runs
`t2_run.py <phase> [--arch A] --shard k/2` for k = 0 and 1 in parallel (at most 2 processes) and writes
`logs/t2_<phase>_<tag>_s<k>.log`, which ends with an `EXIT=<code>` line.

| step | command | exit status |
|---|---|---|
| frozen checks | `test_tcommon.py` | ALL PASS, EXIT=0 (`logs/t2_test_tcommon.log`) |
| built-in checks (v0) | `t2_run.py check` | CHECKS PASS, EXIT=0 (`logs/t2_check.log`; rows superseded in r1) |
| mlp64 + capacity + frontier | `bash t2_pipeline.sh main` (recipe, stage1, stage2, final for mlp64; cap-recipe, cap-stage1, cap-stage2, cap-final; frontier) | every shard EXIT=0; PIPELINE_EXIT=0 |
| fresh seeds, mlp64 | `bash t2_pipeline.sh fresh` (`final --final-phase fresh --seeds 10-19`) | EXIT=0 |
| mlp32 (secondary) | `bash t2_pipeline.sh mlp32` | EXIT=0 |
| fresh seeds, mlp32 | `bash t2_pipeline.sh fresh32` | EXIT=0 |
| tie-rule fix (section 7) | `t2_supersede_v1.py`, then `bash t2_pipeline.sh redo` | EXIT=0, EXIT=0 |
| r1: supersede flop-depth rows | `t2_supersede_r1.py` | EXIT=0 (`logs/t2_supersede_r1.log`) |
| r1: built-in checks | `t2_run.py check` | CHECKS PASS, EXIT=0 (`logs/t2_check_r1.log`) |
| r1: reruns (B1, B2) | `bash t2_pipeline.sh repair1` | every shard EXIT=0; PIPELINE_EXIT=0 (`logs/t2_pipeline_repair1.log`) |
| r1: exploratory (section 4f) | `bash t2_pipeline.sh repair1x` | every shard EXIT=0; PIPELINE_EXIT=0 (`logs/t2_pipeline_repair1x.log`) |
| analysis | `t2_analyze.py > ../logs/t2_analyze.log` | EXIT=0 |

All 64 shard logs end with `EXIT=0` (46 from v0, 18 from r1). No row has an `error` field.

Code identity (`common.code_identity` of `t2_lib.py`, `t2_run.py`, `tcommon.py`, `common.py`) is stored in
every row:
- `023fa22ef2898e6a`: before the tie-rule fix;
- `b0173401eebda198`: after the tie-rule fix (only the two pick functions changed);
- `a9fb252814f7e06d`: r1 (the FLOP depth for i = 1, a duplicate-free pick-row writer, the extra check rows
  and the exploratory phases). Training and evaluation code is identical in all three. The v0 scripts are
  kept unchanged in `code/superseded_t2_r0/`.

The frozen files were unchanged at the start and at the end (sha256 prefixes): `tcommon.py` 84db95a5999d1dd0,
`test_tcommon.py` 123b878be714064d, `common.py` e5efde1fa82dfc60, `e6c_kfac.py` 3d4135d67d6cdd41.

Rows in use: stage 1 1,152 per arch; stage 2 288 per arch; final 200 per arch; fresh 100 (mlp64) and 150
(mlp32); frontier 760; capacity 18 + 576 + 54 + 60; recipes 18 (mlp64) and 72 (mlp32); checks 586;
exploratory 18 + 20. Wall clock: about 1.5 hours for v0 and a few minutes of compute for r1, on a shared
machine.

## 2. Built-in checks and their outcomes
- Step sharing. The 2,000-step point of each stage-2 grid is evaluated inside the 4,000-step run (constant
  lr, seeded batch stream). This equals a separate 2,000-step run with bit-exact parameters in 4 of 4
  test cases. The cases include a run that diverged at step 54 in both versions and a run that diverged
  at step 2,181 (after the 2,000 point). In addition, 12 of 12 stage-2 loop rows equal the stage-1 rows of
  the same configuration and recipe.
- Reproducibility across phases: 55 of 55 frontier runs of width 64 give the same val and test accuracy
  as the final runs with the same model, seed, lr and steps.
- Pairing: the loop's base initialisation equals the `sc-plain-same` net of the same seed: ok.
- The `THEORY.md` section 5 cost table is reproduced exactly: `mlp_25_T3` 26,369 parameters and 66,880
  MACs; `rep_25_T3` 18,049 and 50,496; its FLOP control (13 layers) 51,329 and 50,496.
- r1: the formula depth is exactly MAC-matched for all 432 configurations with i >= 2 (all archs, all
  input sizes). The MAC-closest FLOP control is 13 x 64 for mlp64 planted `mlp_12_T4` (50,496 MACs against
  the loop's 49,984) and 11 x 32 for mlp32 digits10 `lin_13_T2` (12,608 against 12,608): ok.
- Parameter matching over all 96 configurations. On the 64-input tasks (digits2, digits10)
  `sc-plain-param` is within 5% for every configuration. On the 20-input tasks the 24 configurations with
  i = 1 and lin or mlp fail the 5% check. The `plain-param / loop` ratio range is 0.934-1.003 for mlp64 and
  1.000-1.075 for mlp32. The SPEC's rounding rule cannot do better there.
- MAC matching of `sc-plain-flop`: exact (ratio 1.000) for every i >= 2. For i = 1 the MAC-closest depth
  gives a ratio of 0.967-1.063 (mlp64, 20 inputs), 1.000 (mlp64, 64 inputs), 0.945-1.022 (mlp32,
  20 inputs) and 1.000 (mlp32, 64 inputs). The superseded v0 formula depth gave 1.138-1.448, 1.000,
  1.069-1.197 and 0.715-0.869.
- Matching for the picked configurations:

| arch | task | pick | loop params | plain-param params (ratio, within 5%?) | loop MACs | plain-flop net, params | plain-flop MACs (ratio) |
|---|---|---|---|---|---|---|---|
| mlp64 | planted | mlp_12_T4 | 23,509 | 22,209 (0.945, **no**) | 49,984 | 13 x 64, 51,329 | 50,496 (1.010) |
| mlp64 | global | rep_35_T2 | 18,049 | 18,049 (1.000, yes) | 30,016 | 8 x 64, 30,529 | 30,016 (1.000) |
| mlp64 | digits2 | rep_25_T2 | 20,865 | 20,865 (1.000, yes) | 36,928 | 9 x 64, 37,505 | 36,928 (1.000) |
| mlp64 | digits10 | lin_13_T2 | 25,546 | 25,610 (1.003, yes) | 37,504 | 9 x 64, 38,090 | 37,504 (1.000) |
| mlp32 | planted | mlp_35_T2 | 7,041 | 7,041 (1.000, yes) | 9,888 | 10 x 32, 10,209 | 9,888 (1.000) |
| mlp32 | global | add_34_T4 | 4,930 | 4,929 (1.000, yes) | 10,912 | 11 x 32, 11,265 | 10,912 (1.000) |
| mlp32 | digits2 | rep_25_T2 | 6,337 | 6,337 (1.000, yes) | 10,272 | 9 x 32, 10,561 | 10,272 (1.000) |
| mlp32 | digits10 | lin_13_T2 | 8,682 | 8,746 (1.007, yes) | 12,608 | 11 x 32, 12,970 | 12,608 (1.000) |

So for the primary planted comparison the plain-param control has 1,300 (5.5%) fewer parameters than the
loop. Its FLOP control (13 x 64) has 1.010 times the loop's MACs.

## 3. Pre-registered hypotheses (primary first)

### Selection that produced the arms (tuning seeds 100-102, val only)
- Base recipes (lr / steps). mlp64 planted 0.03/4000, global 0.1/2000, digits10 0.03/4000 (E6a's picks).
  mlp64 digits2 0.03/2000 was picked here: lr 0.03 and 0.1 tied at 97.77% mean val, and the tie went to
  the lower lr (section 7).
- Stage 1 (96 configurations at the base recipe). Picks: planted `mlp_12_T4` (mean val 90.90%), global
  `rep_35_T2` (89.82%), digits2 `rep_25_T2` (98.24%), digits10 `lin_13_T2` (97.49%).
- Stage 2 (lr {0.01, 0.03, 0.1} x steps {2000, 4000}). Each arm picked its own recipe; they are listed in
  the cost table, section 5.

### HT5 (primary): sc-loop - sc-plain-param, mlp64. Prediction: FAILS or UNCLEAR.

| task | seeds 0-9: mean [95% CI] w/n | mark | fresh seeds 10-19: mean [95% CI] w/n | mark |
|---|---|---|---|---|
| planted | +1.82 [+1.19, +2.47] 10/10 | **WORKS** | -2.83 [-10.90, +1.76] 6/10 | **UNCLEAR** |
| global | +0.62 [+0.18, +1.01] 9/10 | **WORKS** | +0.19 [-0.13, +0.50] 6/10 | **UNCLEAR** |
| digits2 | +0.22 [-0.50, +1.00] 5/10 | **UNCLEAR** | not rerun (no WORKS) | - |
| digits10 | -0.36 [-0.78, +0.11] 2/10 | **FAILS** | not rerun (no WORKS) | - |

On seeds 0-9 the prediction failed for planted and global. On fresh seeds both of those WORKS marks became
UNCLEAR. The planted fresh result includes one loop run (seed 16) that diverged at step 17 and scored 50%.
Planted caveat: its plain-param control has 5.5% fewer parameters than the loop (section 2). The
exploratory control in section 4f (one more layer, 12% more parameters than the loop) gives a similar gap,
so the shortfall does not explain the seeds 0-9 result.

### HT6: sc-loop - sc-plain-flop, mlp64. Prediction: FAILS.

| task | seeds 0-9 | mark | fresh seeds 10-19 | mark |
|---|---|---|---|---|
| planted | +2.55 [+1.53, +3.50] 9/10 | **WORKS** | -2.76 [-11.05, +1.88] 8/10 | **UNCLEAR** |
| global | +0.27 [-0.36, +0.90] 6/10 | **UNCLEAR** | -0.16 [-0.72, +0.42] 4/10 | **FAILS** (descriptive, not triggered) |
| digits2 | -0.17 [-0.56, +0.22] 4/10 | **FAILS** | not rerun | - |
| digits10 | +0.14 [-0.08, +0.39] 4/10 | **FAILS** | not rerun | - |

The prediction held on digits2 and digits10. It failed on planted on seeds 0-9, and that did not hold on
fresh seeds. For planted (i = 1) the FLOP control is the MAC-closest 13 x 64 net (51,329 parameters,
1.010 times the loop's MACs). The v0 control (17 x 64, 1.338 times the MACs) gave +2.01 and -2.78 with the
same marks (repair section).

### HT6b: sc-loop - sc-plain-train, mlp64 (no prediction in the SPEC)

| task | seeds 0-9 | mark | fresh seeds 10-19 | mark |
|---|---|---|---|---|
| planted | +3.16 [+2.17, +4.15] 10/10 | **WORKS** | -1.96 [-10.16, +2.66] 8/10 | **UNCLEAR** |
| global | +0.84 [+0.39, +1.28] 9/10 | **WORKS** | +0.66 [+0.10, +1.11] 9/10 | **WORKS** |
| digits2 | +0.14 [-0.58, +0.89] 5/10 | **UNCLEAR** | not rerun | - |
| digits10 | -0.28 [-0.75, +0.25] 3/10 | **FAILS** | not rerun | - |

Global is the only primary-table WORKS that held on fresh seeds. A fact needed to read it: the
training-compute-matched control runs more steps than its own val pick. On global, plain-train (3,386
steps) reached 96.81% train and 88.51% test accuracy. Plain-param (2,000 steps) reached 95.23% train and
88.73% test. Hypothesis (not tested): part of this gap is overfitting of the longer-trained plain net
rather than a benefit of the loop.

### HT7: capacity, sc-loop - sc-plain-param in final train accuracy (random labels, mlp32, 10,000 steps)
Stage 1 ran at lr 0.01, the plain mlp32's best lr on the tuning seeds by final train accuracy. At N = 2000,
lr 0.01 and 0.03 tied at 100.00% and the tie went to the lower lr; at N = 4000, lr 0.01 was best (95.42%).
Picks: N = 2000 `rep_23_T2` (100% on the tuning seeds; tie broken by fewer MACs); N = 4000 `add_34_T4`
(95.85% mean train on the tuning seeds; the best of 96 configurations, so this tuning value is optimistic;
its final mean on seeds 0-9 is 92.74%).

| N | mean [95% CI] w/n (train-accuracy points) | mark |
|---|---|---|
| 2000 | +0.00 [+0.00, +0.00] 0/10 | **FAILS** |
| 4000 | -3.44 [-4.94, -1.93] 2/10 | **FAILS** |

At N = 2000 every arm memorised 100% of the labels on every seed, so the test cannot separate the arms
(ceiling). At N = 4000 the loop memorised less than the plain net with the same parameters: 92.74% against
96.18% train accuracy. Accuracy on fresh random labels was 49.3-50.2% for every arm (chance), as expected.

## 4. Secondary and exploratory items (labelled; not primary evidence)

### 4a. Secondary: sc-loop - sc-plain-same, mlp64
planted +2.35 [+1.49, +3.30] 10/10 WORKS; global +0.62 [+0.18, +1.01] 9/10 WORKS (the same net as
plain-param for rep); digits2 +0.22 [-0.50, +1.00] 5/10 UNCLEAR; digits10 +0.19 [-0.19, +0.58] 5/10
UNCLEAR. Fresh seeds: planted -2.37 [-10.61, +2.47] 7/10 UNCLEAR; global +0.19 [-0.13, +0.50] 6/10 UNCLEAR.

### 4b. Secondary: mlp32 repeats (HT5, HT6, and also HT6b and plain-same)
Stage-1 picks: planted `mlp_35_T2`, global `add_34_T4`, digits2 `rep_25_T2`, digits10 `lin_13_T2`.
Base recipes: planted 0.01/2000, global 0.03/2000, digits2 0.03/4000, digits10 0.03/2000.
Fresh seeds 10-19 were run for every task with a WORKS on seeds 0-9 in any marked comparison (planted,
global, digits10); all five arms were rerun there. Fresh cells without a WORKS on seeds 0-9 are descriptive.

| comparison | planted | global | digits2 | digits10 |
|---|---|---|---|---|
| HT5 loop - plain-param, seeds 0-9 | +0.11 [-0.68, +0.93] 6/10 UNCLEAR | +0.43 [+0.12, +0.78] 7/10 UNCLEAR | -0.14 [-0.94, +0.64] 5/10 UNCLEAR | +0.94 [+0.44, +1.44] 9/10 **WORKS** |
| HT5 fresh seeds 10-19 | -0.26 [-1.29, +0.75] 5/10 UNCLEAR | +0.33 [-0.08, +0.72] 8/10 UNCLEAR | - | +0.06 [-0.50, +0.58] 4/10 UNCLEAR |
| HT6 loop - plain-flop, seeds 0-9 | +0.42 [-0.62, +1.42] 6/10 UNCLEAR | +20.08 [+7.92, +32.21] 7/10 **WORKS** | -0.61 [-1.08, -0.11] 2/10 FAILS | +2.89 [+1.92, +3.78] 10/10 **WORKS** |
| HT6 fresh seeds 10-19 | -0.18 [-1.22, +0.88] 5/10 UNCLEAR | +12.07 [+0.10, +24.36] 6/10 **WORKS** | - | +1.69 [+0.97, +2.36] 9/10 **WORKS** |
| HT6b loop - plain-train, seeds 0-9 | +0.59 [-0.33, +1.47] 7/10 UNCLEAR | +0.69 [+0.44, +0.95] 10/10 **WORKS** | -0.14 [-0.94, +0.64] 5/10 UNCLEAR | +0.97 [+0.47, +1.47] 9/10 **WORKS** |
| HT6b fresh seeds 10-19 | +0.31 [-0.57, +1.33] 5/10 UNCLEAR | +0.97 [+0.45, +1.48] 9/10 **WORKS** | - | +0.03 [-0.53, +0.58] 4/10 UNCLEAR |
| loop - plain-same, seeds 0-9 | +0.62 [+0.27, +1.00] 8/10 **WORKS** | +0.43 [+0.12, +0.78] 7/10 UNCLEAR | -0.14 [-0.94, +0.64] 5/10 UNCLEAR | +0.42 [-0.03, +0.83] 7/10 UNCLEAR |
| loop - plain-same, fresh seeds 10-19 | +0.07 [-0.49, +0.64] 4/10 UNCLEAR | +0.33 [-0.08, +0.72] 8/10 UNCLEAR | - | +0.28 [-0.14, +0.69] 6/10 UNCLEAR |

- The mlp32 global HT6 WORKS comes from failures of the 11 x 32 FLOP control at its val-picked lr of 0.1.
  5 of 10 control runs failed on seeds 0-9 (4 diverged; seed 9 collapsed with 50.6% train and 49.9% test).
  3 of 10 failed on seeds 10-19 (2 diverged; seed 15 collapsed with 50.9% train and 49.7% test).
- The mlp32 digits10 HT6 WORKS held on fresh seeds. Its control is the MAC-closest 11 x 32 net (r1). It
  reached 100% train accuracy but 93.67% test on seeds 0-9 (loop 96.56%). On the tuning seeds it was
  unstable at lr 0.03 (mean val 77.3% at 2,000 steps and 65.4% at 4,000 steps), so lr 0.01 was picked.
  Hypothesis (not tested): this gap comes from a deep, narrow plain net that is hard to train and
  generalises worse with SGD, not from useful extra capacity of the loop. The other digits10 WORKS marks
  (HT5, HT6b) did not hold on fresh seeds.
- The mlp32 planted loop - plain-same WORKS (+0.62 on seeds 0-9) did not hold on fresh seeds (+0.07,
  UNCLEAR).
- The mlp32 global HT6b WORKS held on fresh seeds, as it did for mlp64.

### 4c. Secondary: efficiency frontier (descriptive)
Plain nets of widths {16, 24, 32, 48, 64, 96, 128} x depths {1, 2, 3, 5, 8} (35 nets per task), plus the
picked mlp64 loop configuration on bases of width {16, 32, 64}. Every net uses the task's mlp64 base
recipe; seeds 0-4; test accuracy %. "Best plain with <= params" is the best mean among plain nets with at
most the loop's parameters. It is chosen on test means, so it favours the plain side.

| task | loop | base width | params | MACs | loop test % (sd) | best plain with <= params | loop - that | best plain with <= MACs | loop - that |
|---|---|---|---|---|---|---|---|---|---|
| planted | mlp_12_T4 | 16 | 2,053 | 4,816 | 92.86 (0.84) | 90.34 | +2.52 | 90.34 | +2.52 |
| planted | mlp_12_T4 | 32 | 6,645 | 14,752 | 91.54 (1.40) | 90.34 | +1.20 | 90.34 | +1.20 |
| planted | mlp_12_T4 | 64 | 23,509 | 49,984 | 90.59 (1.30) | 90.34 | +0.25 | 90.34 | +0.25 |
| global | rep_35_T2 | 16 | 1,441 | 2,128 | 90.20 (1.40) | 90.88 | -0.68 | 90.88 | -0.68 |
| global | rep_35_T2 | 32 | 4,929 | 7,840 | 89.86 (0.59) | 90.88 | -1.02 | 90.88 | -1.02 |
| global | rep_35_T2 | 64 | 18,049 | 30,016 | 89.25 (0.60) | 90.88 | -1.62 | 90.88 | -1.62 |
| digits2 | rep_25_T2 | 16 | 2,145 | 3,088 | 95.94 (1.05) | 97.11 | -1.17 | 97.11 | -1.17 |
| digits2 | rep_25_T2 | 32 | 6,337 | 10,272 | 96.17 (1.08) | 97.39 | -1.22 | 97.39 | -1.22 |
| digits2 | rep_25_T2 | 64 | 20,865 | 36,928 | 96.39 (0.71) | 97.39 | -1.00 | 97.44 | -1.06 |
| digits10 | lin_13_T2 | 16 | 3,322 | 4,768 | 77.94 (38.45) | 97.50 | -19.56 | 97.94 | -20.00 |
| digits10 | lin_13_T2 | 32 | 8,682 | 12,608 | 96.67 (0.81) | 97.94 | -1.28 | 97.94 | -1.28 |
| digits10 | lin_13_T2 | 64 | 25,546 | 37,504 | 96.61 (1.10) | 97.94 | -1.33 | 97.94 | -1.33 |

- 3 of 12 loop points sit above the plain frontier at their parameter count, and 3 of 12 at their MAC
  count. All 3 are the planted points.
- At width 64 the planted loop is only +0.25 above the frontier, in practice a tie. The 16 x 3 plain net
  (897 parameters, 90.34%) does about as well as the width-64 loop (90.59%). It does better than every
  64-wide plain net in the grid (best: 64 x 8, 87.96%). So the planted HT5 gain is relative to plain nets
  of width 64; at the base recipe a narrow plain net does about as well as the 64-wide loop. The width-16
  loop's +2.52 over the frontier is a descriptive gap (no mark, seeds 0-4).
- Best plain net of the whole grid: planted 16 x 3 (897 parameters) 90.34%; global 16 x 5 (1,441) 90.88%;
  digits2 128 x 2 (24,961) 97.44%; digits10 64 x 1 (4,810) 97.94%. The 5 x 64 base scores 87.79%, 88.72%,
  96.56% and 96.39%, so on every task a smaller or shallower plain net beat the base at this recipe.
- The digits10 width-16 loop mean includes one collapsed run (seed 4: 9.2% test with finite loss).
- Figure: `figures/t2_frontier.png`. Plotted means: `figures/t2_frontier.csv`; per-seed rows:
  `figures/t2_frontier_runs.csv`.

### 4d. Secondary: stage-1 landscape (mlp64, tuning seeds, base recipe)
Every loop ran at the plain net's tuned base recipe in stage 1. Diverged loop runs by variant and T, four
tasks pooled:

| variant | T = 2 | T = 3 | T = 4 |
|---|---|---|---|
| rep | 0/72 | 15/72 | 18/72 |
| add | 0/72 | 16/72 | 23/72 |
| lin | 5/120 | 15/120 | 23/120 |
| mlp | 0/120 | 11/120 | 5/120 |

Per task: planted 30, global 83 (base lr 0.1), digits2 0, digits10 18 of 288. No plain net was run at
these recipes in stage 1, so the stage-1 counts compare loops with each other, not with plain nets. Mean
val over configurations (diverged runs at chance) falls with T on planted (88.10, 83.91, 78.76%), global
(83.16, 70.25, 70.25%) and digits10 (96.39, 90.98, 81.03%). It is flat on digits2 (97.44, 97.39, 97.35%).
For mlp32, 28 of 1,152 stage-1 runs diverged, 23 of them on digits10.

### 4e. Exploratory sensitivity (not pre-registered; the marks above stand)
Dropping the seed pairs that contain a diverged run gives these values:
- mlp64 fresh planted (seed 16 dropped): loop - plain-param +1.04 [+0.08, +2.05] 6/9; loop - plain-flop
  +1.23 [+0.28, +2.12] 8/9; loop - plain-train +1.98 [+0.91, +2.93] 8/9.
- mlp32 HT6 global, seeds 0-9 (4 seeds dropped): +6.66 [-0.60, +20.13] 3/6. Fresh (2 dropped):
  +4.93 [-0.54, +15.34] 4/8.
- mlp32 HT6 global, dropping every failed run (diverged or collapsed): seeds 0-9 (5 dropped)
  +0.02 [-0.86, +0.90] 2/5; fresh (3 dropped) -0.19 [-0.70, +0.32] 3/7.

Pooled seeds 0-19 (descriptive), mlp64: planted loop - plain-param -0.50 [-4.71, +1.91] 16/20; global
loop - plain-param +0.41 [+0.13, +0.68] 15/20; global loop - plain-train +0.75 [+0.39, +1.07] 18/20.

### 4f. Exploratory (r1, suggested by the review; not pre-registered): planted loop vs plain-param + 1 layer
Question: is the HT5 planted gain on seeds 0-9 only the 5.5% parameter shortfall of `sc-plain-param`? Control:
a 7 x 64 plain net, 26,369 parameters (12% more than the loop's 23,509), 25,920 MACs. It got the same stage-2
grid and pick rule (pick 0.01/4000, mean val 88.12%; 3 of 9 tuning runs diverged, all at lr 0.1). Then seeds
0-19, one test read per seed.
- Seeds 0-9: control 87.73% test, 0 failed runs. Loop - control +2.81 [+2.35, +3.28] 10/10 (WORKS by the
  usual rule; exploratory).
- Seeds 10-19: control 88.84%, 0 failed runs. Loop - control -2.43 [-10.52, +2.04] 8/10 (UNCLEAR); without
  seed 16 (the diverged loop run) +1.46 [+0.56, +2.29] 8/9.
So the shortfall does not explain the seeds 0-9 gap. The fresh-seed picture is the same as for HT5.

No idea from `LITERATURE.md` was tested.

## 5. Parameters, MACs per example and training MACs for every arm (final seeds 0-9)

| arch | task | arm | net | lr | steps | params | MACs/example | training MACs | test % mean (sd) | diverged |
|---|---|---|---|---|---|---|---|---|---|---|
| mlp64 | planted | loop | mlp_12_T4 | 0.03 | 4000 | 23,509 | 49,984 | 3.84e10 | 90.55 (1.80) | 0 |
| mlp64 | planted | plain-same | 5 x 64 | 0.03 | 4000 | 18,049 | 17,728 | 1.36e10 | 88.20 (1.52) | 0 |
| mlp64 | planted | plain-param | 6 x 64 | 0.03 | 4000 | 22,209 | 21,824 | 1.68e10 | 88.72 (1.61) | 0 |
| mlp64 | planted | plain-flop | 13 x 64 | 0.01 | 4000 | 51,329 | 50,496 | 3.88e10 | 88.00 (1.27) | 0 |
| mlp64 | planted | plain-train | 6 x 64 | 0.03 | 9161 | 22,209 | 21,824 | 3.84e10 | 87.38 (2.06) | 0 |
| mlp64 | global | loop | rep_35_T2 | 0.1 | 2000 | 18,049 | 30,016 | 1.15e10 | 89.35 (0.65) | 0 |
| mlp64 | global | plain-same | 5 x 64 | 0.1 | 2000 | 18,049 | 17,728 | 6.81e9 | 88.73 (0.59) | 0 |
| mlp64 | global | plain-param | 5 x 64 | 0.1 | 2000 | 18,049 | 17,728 | 6.81e9 | 88.73 (0.59) | 0 |
| mlp64 | global | plain-flop | 8 x 64 | 0.1 | 2000 | 30,529 | 30,016 | 1.15e10 | 89.08 (0.73) | 0 |
| mlp64 | global | plain-train | 5 x 64 | 0.1 | 3386 | 18,049 | 17,728 | 1.15e10 | 88.51 (0.68) | 0 |
| mlp64 | digits2 | loop | rep_25_T2 | 0.03 | 2000 | 20,865 | 36,928 | 1.42e10 | 96.78 (0.95) | 0 |
| mlp64 | digits2 | plain-same | 5 x 64 | 0.03 | 2000 | 20,865 | 20,544 | 7.89e9 | 96.56 (0.80) | 0 |
| mlp64 | digits2 | plain-param | 5 x 64 | 0.03 | 2000 | 20,865 | 20,544 | 7.89e9 | 96.56 (0.80) | 0 |
| mlp64 | digits2 | plain-flop | 9 x 64 | 0.03 | 2000 | 37,505 | 36,928 | 1.42e10 | 96.94 (0.56) | 0 |
| mlp64 | digits2 | plain-train | 5 x 64 | 0.03 | 3595 | 20,865 | 20,544 | 1.42e10 | 96.64 (0.76) | 0 |
| mlp64 | digits10 | loop | lin_13_T2 | 0.03 | 4000 | 25,546 | 37,504 | 2.88e10 | 96.47 (0.80) | 0 |
| mlp64 | digits10 | plain-same | 5 x 64 | 0.03 | 4000 | 21,450 | 21,120 | 1.62e10 | 96.28 (0.89) | 0 |
| mlp64 | digits10 | plain-param | 6 x 64 | 0.03 | 2000 | 25,610 | 25,216 | 9.68e9 | 96.83 (0.89) | 0 |
| mlp64 | digits10 | plain-flop | 9 x 64 | 0.03 | 2000 | 38,090 | 37,504 | 1.44e10 | 96.33 (0.93) | 0 |
| mlp64 | digits10 | plain-train | 6 x 64 | 0.03 | 5949 | 25,610 | 25,216 | 2.88e10 | 96.75 (1.00) | 0 |
| mlp32 | planted | loop | mlp_35_T2 | 0.01 | 2000 | 7,041 | 9,888 | 3.80e9 | 89.48 (1.48) | 0 |
| mlp32 | planted | plain-same | 5 x 32 | 0.01 | 2000 | 4,929 | 4,768 | 1.83e9 | 88.85 (1.67) | 0 |
| mlp32 | planted | plain-param | 7 x 32 | 0.03 | 4000 | 7,041 | 6,816 | 5.23e9 | 89.36 (1.81) | 0 |
| mlp32 | planted | plain-flop | 10 x 32 | 0.01 | 4000 | 10,209 | 9,888 | 7.59e9 | 89.05 (2.29) | 0 |
| mlp32 | planted | plain-train | 7 x 32 | 0.01 | 2901 | 7,041 | 6,816 | 3.80e9 | 88.88 (1.43) | 0 |
| mlp32 | global | loop | add_34_T4 | 0.03 | 2000 | 4,930 | 10,912 | 4.19e9 | 90.12 (0.52) | 0 |
| mlp32 | global | plain-same | 5 x 32 | 0.03 | 2000 | 4,929 | 4,768 | 1.83e9 | 89.69 (0.74) | 0 |
| mlp32 | global | plain-param | 5 x 32 | 0.03 | 2000 | 4,929 | 4,768 | 1.83e9 | 89.69 (0.74) | 0 |
| mlp32 | global | plain-flop | 11 x 32 | 0.1 | 4000 | 11,265 | 10,912 | 8.38e9 | 70.03 (21.14) | 4 (+1 collapsed) |
| mlp32 | global | plain-train | 5 x 32 | 0.03 | 4577 | 4,929 | 4,768 | 4.19e9 | 89.43 (0.47) | 0 |
| mlp32 | digits2 | loop | rep_25_T2 | 0.03 | 2000 | 6,337 | 10,272 | 3.94e9 | 96.28 (1.14) | 0 |
| mlp32 | digits2 | plain-same | 5 x 32 | 0.03 | 4000 | 6,337 | 6,176 | 4.74e9 | 96.42 (0.56) | 0 |
| mlp32 | digits2 | plain-param | 5 x 32 | 0.03 | 4000 | 6,337 | 6,176 | 4.74e9 | 96.42 (0.56) | 0 |
| mlp32 | digits2 | plain-flop | 9 x 32 | 0.03 | 2000 | 10,561 | 10,272 | 3.94e9 | 96.89 (1.02) | 0 |
| mlp32 | digits2 | plain-train | 5 x 32 | 0.03 | 3326 | 6,337 | 6,176 | 3.94e9 | 96.42 (0.56) | 0 |
| mlp32 | digits10 | loop | lin_13_T2 | 0.03 | 4000 | 8,682 | 12,608 | 9.68e9 | 96.56 (0.94) | 0 |
| mlp32 | digits10 | plain-same | 5 x 32 | 0.03 | 2000 | 6,634 | 6,464 | 2.48e9 | 96.14 (0.82) | 0 |
| mlp32 | digits10 | plain-param | 7 x 32 | 0.03 | 4000 | 8,746 | 8,512 | 6.54e9 | 95.61 (1.21) | 0 |
| mlp32 | digits10 | plain-flop | 11 x 32 | 0.01 | 2000 | 12,970 | 12,608 | 4.84e9 | 93.67 (1.22) | 0 |
| mlp32 | digits10 | plain-train | 7 x 32 | 0.03 | 5925 | 8,746 | 8,512 | 9.68e9 | 95.58 (1.20) | 0 |

Exploratory arm (section 4f): mlp64 planted plain-param+1, 7 x 64, lr 0.01, 4000 steps, 26,369 parameters,
25,920 MACs, test 87.73% (seeds 0-9), 0 diverged.

Capacity arms (mlp32, 10,000 steps; the train accuracy is the measured quantity):

| N | arm | net | lr | params | MACs/example | training MACs | train % mean (sd) | diverged |
|---|---|---|---|---|---|---|---|---|
| 2000 | loop | rep_23_T2 | 0.01 | 4,929 | 6,816 | 1.31e10 | 100.00 (0.00) | 0 |
| 2000 | plain-param | 5 x 32 | 0.01 | 4,929 | 4,768 | 9.15e9 | 100.00 (0.00) | 0 |
| 2000 | plain-flop | 7 x 32 | 0.01 | 7,041 | 6,816 | 1.31e10 | 100.00 (0.00) | 0 |
| 4000 | loop | add_34_T4 | 0.01 | 4,930 | 10,912 | 2.10e10 | 92.74 (1.99) | 0 |
| 4000 | plain-param | 5 x 32 | 0.01 | 4,929 | 4,768 | 9.15e9 | 96.18 (1.82) | 0 |
| 4000 | plain-flop | 11 x 32 | 0.03 | 11,265 | 10,912 | 2.10e10 | 94.41 (1.38) | 0 |

Fresh-seed arms use the same nets and recipes as the rows above. Their costs are in `logs/t2_analyze.log`.

## 6. Divergences and failures
A run counts as diverged if any of its rows diverged. Collapses are judged at the run's last step.
- Error rows: 0 in every phase.
- Final seeds 0-9: mlp64 had 0 failed runs in 200. mlp32 had 5 failed runs, all global plain-flop:
  4 diverged (seeds 0, 1, 3, 5, at steps 3,719, 2,123, 3,793 and 2,319) and 1 collapsed (seed 9).
- Fresh seeds 10-19: mlp64 loop 1/20 diverged (planted seed 16, at step 17). mlp32 global plain-flop
  3/10 failed (seeds 11 and 19 diverged; seed 15 collapsed). No other fresh run failed (100 mlp64 and 150
  mlp32 runs).
- Tuning. Stage-1 loops diverged in 131/1,152 runs (mlp64) and 28/1,152 (mlp32). Stage-2 runs diverged as
  follows (mlp64 / mlp32, of 36 runs each): loop 6 / 7, plain-flop 5 / 5, plain-param 3 / 1, plain-same
  2 / 1. That is 30 runs, all at lr 0.1. One of them (mlp64 global loop, lr 0.1, seed 100) diverged at
  step 3,487, after its 2,000-step row. Capacity stage 1: 4/576; capacity stage 2 loop: 2/18. Exploratory
  stage 2 (section 4f): 3/9, all at lr 0.1.
- Collapses: stage 1 45 (32 mlp64, 13 mlp32); stage 2 20; recipe grids 3 (mlp32); capacity tuning 20
  (cap-recipe 3, cap-stage1 1, cap-stage2 16; by lr: 1 at 0.01, 3 at 0.03, 16 at 0.1); final 1 and
  fresh 1 (the mlp32 global plain-flop seeds 9 and 15); frontier 1 (the digits10 width-16 loop, seed 4).
- The full per-phase table and the list of every failed final and fresh run are in
  `logs/t2_analyze.log`, section "Divergences".

## 7. Deviations from the SPEC, and corrections
1. **Tie-rule defect, corrected (v1 rows superseded).** My first pick functions compared means rounded
   to 1e-9. Exact ties in counts then differed by about 2e-8 because accuracies are stored as float32. So
   my documented tie-break (fewer MACs or fewer steps, then the lower lr or the fixed config order) was
   not applied. On the current rows the v1 rule would change 5 picks:
   - the mlp64 digits2 base recipe (lr 0.1 was picked over the tied 0.03);
   - the mlp64 digits2 plain-same recipe;
   - the mlp64 digits2 plain-param recipe (the same net as plain-same for a rep loop);
   - the mlp64 digits10 plain-param recipe (4000 steps was picked over the tied 2000);
   - the mlp32 digits2 stage-1 configuration (`mlp_15_T4` was picked over the tied, cheaper `rep_25_T2`).

   The fix compares means within 1e-6. The smallest real difference is at least 8e-5.
   `code/t2_supersede_v1.py` moved 15 affected JSONL files unchanged to `results/superseded/*_v1_tiebug.jsonl`.
   It wrote back only the rows that do not depend on those picks, as the exact original lines. The moved
   files hold 3,119 rows. 2,256 unaffected rows were carried back and 863 rows were superseded (782 run
   rows and 81 pick rows; the per-file counts are in `logs/t2_supersede_v1.log`). `t2_pipeline.sh redo`
   then reran the missing runs. Because the v1 base recipe for mlp64 digits2 differed, the v1 stage-1
   pick there was `mlp_24_T2`, not `rep_25_T2`. In v1, mlp64 HT5 digits2 (`mlp_24_T2`) was -0.28 (FAILS)
   and HT6 digits2 was +4.92 (WORKS, from one diverged control seed). Those numbers are superseded and
   are not used anywhere above. The SPEC's own tie rule (fewer MACs) does not decide between two learning
   rates at equal cost, so the v1 picks did not break the SPEC. They broke my documented procedure.
2. **Check defect, corrected.** The first version of the step-sharing check compared NaN parameters
   with `torch.equal` and reported a false failure. Its record is in
   `results/superseded/t2_check_v1_nan_compare_bug.jsonl`. The corrected check treats NaN as equal and
   also compares the divergence step.
3. `sc-plain-train` has no stage-2 grid of its own. The SPEC fixes its lr (the loop's) and its steps (the
   formula), so the grid does not apply.
4. Planted mlp64 pick `mlp_12_T4`: the SPEC's rounding rule gives a plain-param net with 5.5% fewer
   parameters (outside the SPEC's 5%). For the 20-input tasks no integer number of width-w layers can
   match i = 1 lin/mlp paths within 5%. I decided before seeing results to keep the rule's net and to
   report the mismatch. Section 4f tests a net with more parameters than the loop (exploratory). Its
   plain-flop control is the MAC-closest 13 x 64 net (ratio 1.010).
5. Capacity: the SPEC gives no base recipe for random labels. Stage 1 used the plain mlp32's best lr on
   the tuning seeds by final train accuracy (0.01 for both N; tied with 0.03 at N = 2000). Steps were fixed
   at 10,000, and configurations were selected separately for each N.
6. Frontier: every net, loops included, used the task's mlp64 base recipe; nothing was tuned per size.
   Plain nets of other sizes may prefer other recipes, so the frontier is descriptive only. It has no
   marks, so the fresh-seed rule was not applied to it.
7. The 2,000-step grid points are read inside the 4,000-step runs. This is exact (section 2) and saves
   compute.
8. Divergence handling: at the first non-finite loss the step is applied (as `common.sgd_steps` would do)
   and training stops. Predictions were then non-finite in every case, so these runs were scored at
   chance.
9. Tuning-seed rows do not read the test set (`test` is null).
10. Fresh seeds 10-19 were run for every task with a WORKS on seeds 0-9 in any marked comparison (HT5,
    HT6, HT6b, plain-same) on a standard task, for both archs, following SPEC "What would change the
    conclusions". On each triggered task all five arms were rerun. The non-triggered fresh comparisons
    are descriptive. v0 checked only HT5, HT6 and HT6b and missed mlp32 planted (repair B2).
11. The "collapsed" count, the sensitivity lines and the pooled 0-19 numbers are my additions. They are
    labelled and do not change any mark.
12. `sc-plain-flop` for i = 1: I read the SPEC's "the closest depth" as the depth whose plain MACs per
    example are closest to the loop's, with ties to fewer MACs. v0 used the formula depth for i = 1 and
    did not list it (repair B1).
13. Section 4f is an exploratory arm added after the review. It is labelled and changes no mark.

## 8. What I could not do or did not do
- Nothing primary or secondary was cut. Wall clock was about 1.5 h for v0 and well under 1 h for r1,
  under the 4 h budget.
- I did not test why the planted loop helps on seeds 0-9 or why it sometimes diverges. Any mechanism
  (for example input injection at layer 1 acting as iterative refinement, or the loop acting as a
  regulariser) is an untested hypothesis. I also did not test why the 11 x 32 plain net does worse on
  mlp32 digits10.
- Training-compute matching follows the SPEC's MAC formula. It does not count Python overhead, and I did
  not measure wall-clock cost.
- The frontier uses one recipe per task. I did not run a frontier with per-size tuning.
- The review's other extra checks (its E3 grid edge, E4 capacity at lr 0.003, E6 planted loop on seeds
  20-39) are in `verify/T2_r1/`. I did not repeat them and cite no numbers from them.

## Repair after review round 1
Review: `verify/T2_r1/REVIEW.md` (3 blocking issues, 10 non-blocking). I confirmed all three blocking issues
from the records and the code. All pre-registered hypotheses and the mark rule are unchanged. No primary
(mlp64) mark changed.

### B1. FLOP control for i = 1 was not the SPEC's "closest depth" (confirmed)
- Confirmed. v0's `t2_lib.control_depth` used the formula depth 5 + (T - 1)(j - i + 1 + p) for every i.
  For i = 1 the looped layer 1 reads the d_in-wide input, so the formula is not MAC-matched when d_in != w.
  Affected picks: mlp64 planted `mlp_12_T4` (17 x 64, MAC ratio 1.338; closest 13 x 64, 1.010) and mlp32
  digits10 `lin_13_T2` (9 x 32, 0.838; closest 11 x 32, 1.000). mlp64 digits10 `lin_13_T2` has d_in = w,
  so its depth stays 9.
- Code. New `t2_lib.depth_flop_closest` (formula depth for i >= 2; MAC-closest depth for i = 1, ties to
  fewer MACs), used by `control_depth`. `t2_run.py check` now records the depth used and the formula
  depth's MAC ratio, and checks both cells above plus exact matching for all 432 i >= 2 configurations
  (pass).
- Records. `code/t2_supersede_r1.py` moved 14 files unchanged to `results/superseded/*_r1_flopdepth.jsonl`
  (1,816 rows) and wrote back the 1,154 unaffected rows as the exact original lines. Superseded: 584 check
  rows, 36 stage-2 rows, 20 final rows, 20 fresh rows and 2 pick rows (`logs/t2_supersede_r1.log`).
- Reruns (`t2_pipeline.sh repair1`, code `a9fb252814f7e06d`): the full stage-2 grid of both new controls
  on the tuning seeds (9 runs each), their val picks, then seeds 0-9 and 10-19. Picks: 13 x 64 at
  0.01/4000 (mean val 88.30%); 11 x 32 at 0.01/2000 (93.96%).

| cell | seeds | before (v0 control) | after (MAC-closest control) |
|---|---|---|---|
| mlp64 planted HT6 (primary arch) | 0-9 | +2.01 [+1.21, +2.75] 8/10 WORKS | +2.55 [+1.53, +3.50] 9/10 WORKS |
| mlp64 planted HT6 | 10-19 | -2.78 [-10.82, +1.77] 7/10 UNCLEAR | -2.76 [-11.05, +1.88] 8/10 UNCLEAR |
| mlp64 planted HT6 sensitivity, seed 16 dropped | 10-19 | +1.07 [+0.13, +2.07] 7/9 | +1.23 [+0.28, +2.12] 8/9 |
| mlp32 digits10 HT6 (secondary) | 0-9 | +0.78 [+0.14, +1.53] 7/10 WORKS | +2.89 [+1.92, +3.78] 10/10 WORKS |
| mlp32 digits10 HT6 | 10-19 | +0.14 [-0.50, +0.83] 5/10 UNCLEAR | +1.69 [+0.97, +2.36] 9/10 WORKS |

- Effect. The mlp64 marks are unchanged; the numbers change. The mlp32 digits10 HT6 fresh mark changes
  from UNCLEAR to WORKS. So the v0 sentence "The digits10 WORKS marks (HT5, HT6, HT6b) did not hold on
  fresh seeds" was wrong for HT6 and is corrected in section 4b. Paired difference of the two controls
  (MAC-closest minus formula): mlp64 planted -0.53 [-1.49, +0.35] 4/10 (seeds 0-9); mlp32 digits10
  -2.11 [-3.06, -1.14] 1/10 (seeds 0-9) and -1.56 [-2.45, -0.72] 2/10 (seeds 10-19).

### B2. A secondary WORKS was reported without its fresh-seed check (confirmed)
- Confirmed. v0's fresh-seed trigger looked only at HT5, HT6 and HT6b. The secondary mlp32 planted
  loop - plain-same WORKS (+0.62 [+0.27, +1.00] 8/10) had no fresh run.
- Code. `t2_analyze.py` now triggers on every marked comparison (plain-same included) and prints a
  fresh-seed coverage line for each triggered cell. All 13 triggered cells (7 mlp64, 6 mlp32) are complete.
- Reruns: mlp32 planted, all five arms, seeds 10-19 (50 runs, 0 failed).
- Before: WORKS on seeds 0-9, no fresh check. After: fresh +0.07 [-0.49, +0.64] 4/10 UNCLEAR. The other
  new fresh planted cells (descriptive): HT5 -0.26 UNCLEAR, HT6 -0.18 UNCLEAR, HT6b +0.31 UNCLEAR.

### B3. Wrong stage-2 divergence count (confirmed)
- Confirmed. v0's `s_divergence` counted only the first row of each run, so it missed the mlp64 global
  loop run (lr 0.1, seed 100) that diverged at step 3,487, after its 2,000-step row. It also judged
  collapses at the 2,000-step row.
- Code. `t2_analyze.runs_of` groups rows into runs; a run is diverged if any row diverged, and collapse
  is judged at its last row.
- Before: "loop 5 / 7, plain-flop 5 / 3, plain-param 3 / 1, plain-same 2 / 1; 28 runs, 27 at lr 0.1 and 1
  at lr 0.03" (the list summed to 27). After (also with the B1 reruns): loop 6 / 7, plain-flop 5 / 5,
  plain-param 3 / 1, plain-same 2 / 1; 30 runs, all at lr 0.1. The lr 0.03 divergence was a superseded
  17 x 64 control run. On the v0 rows the correct total was 28.

### Non-blocking items
1. mlp32 global HT6 control failures: now "5 of 10 (4 diverged, 1 collapsed)" and "3 of 10 (2 diverged,
   1 collapsed)", with a sensitivity line that drops every failed run (section 4e). Applied.
2. Parameter shortfall of planted plain-param: I ran the suggested 7 x 64 control myself (section 4f).
   My numbers equal the review's. Applied.
3. Grid edge (review E3, E4): not repeated; no numbers cited (section 8).
4. Planted loop divergence rate on extra seeds (review E6): not repeated; no change needed.
5. "Loops were harder to train" now says "at the plain net's base recipe" and that no plain net ran at
   those recipes in stage 1. Applied.
6. Frontier: the tie at width 64 and the 16 x 3 net are now stated (section 4c). Applied.
7. Deviation 1: the v1 rule flips 5 picks on the current rows, and the v1 digits2 loop was `mlp_24_T2`.
   Both computed by the analysis script and applied.
8. Section 2: the i = 1 MAC ratios of all archs and input sizes are now listed. Applied.
9. HT7: "tied" at N = 2000, and the optimistic tuning mean is stated. Applied.
10. `logs/t2_analyze.log` collapse counts are now taken at the last step of each run (B3 code). Applied.

### Verdicts unchanged by the repair
Every other mark in sections 3 and 4 is the same as in v0: HT5 (all cells, both seed sets), HT6 global,
digits2, digits10 (mlp64), HT6b (all), HT7, and all mlp32 marks except mlp32 digits10 HT6 fresh. The
complete list is the "Verdict summary" at the end of `logs/t2_analyze.log`; the v0 list is at the end of
`logs/t2_analyze_before_r1.log`.

## Files
- Code: `code/t2_lib.py`, `code/t2_run.py`, `code/t2_pipeline.sh`, `code/t2_analyze.py`,
  `code/t2_supersede_v1.py`, `code/t2_supersede_r1.py`; v0 versions in `code/superseded_t2_r0/`.
- Records: `results/t2_*.jsonl` (in use), `results/superseded/` (v1 tie-rule, check-bug and r1 flop-depth
  files), `results/t2_picks.jsonl` (picks, for reading only; the analysis recomputes picks from the run
  rows).
- Logs: `logs/t2_*.log`, including `logs/t2_analyze.log` (all numbers), `logs/t2_analyze_before_r1.log`
  (v0 analysis output) and `logs/t2_pipeline_*.log`.
- Figure: `figures/t2_frontier.png` with `figures/t2_frontier.csv` and `figures/t2_frontier_runs.csv`.

## Review round 2 notes added by the orchestrator (`verify/T2_r2/REVIEW.md`; no blocking issues)
The round-2 reviewer confirmed that the three round-1 blocking issues were fixed (93 of 93 rerun rows match,
1,565 numbers checked, 0 mismatches). One note changes how HT6b should be read:
- **HT6b = HT5 + (plain-param - plain-train), per seed.** The second term, measured on test
  (`verify/T2_r2/decompose.log`), is +1.34 [+0.78, +1.91] on planted (seeds 0-9) and +0.87 [+0.20, +1.63] on fresh
  seeds; on global +0.22 [-0.11, +0.53] and +0.46 [-0.07, +0.86] fresh. Training the plain net longer raised its
  train accuracy (+2.85 planted, +1.58 global) and lowered its test accuracy. So most of the only primary WORKS that
  held on fresh seeds (global HT6b, +0.66) comes from the compute-matched control overfitting when trained longer.
  The loop against the parameter-matched net on global fresh seeds is +0.19 (UNCLEAR). This is measured, not a
  hypothesis.
- Other notes (wording only): the "55 of 55 frontier runs of width 64" are 55 matched row pairs from 45 distinct
  runs; the four mlp32 planted fresh cells are new in the repair (no earlier value); `results/t2_picks.jsonl` lacks
  `fresh_recipe` rows for the first fresh phases, but every fresh row uses the current pick (checked by the
  reviewer). Grid-edge and architecture-search checks (val only) did not explain the planted gaps.
