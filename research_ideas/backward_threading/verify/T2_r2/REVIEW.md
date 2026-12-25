# Review of RESULT_T2.md, round 2 (after the round-1 repair)

Reviewer for group T2, 2026-12-24. I checked the repaired RESULT against `SPEC.md` (section 0 and T2), the
builder's scripts (`code/t2_*.py`), all T2 JSONL files and the superseded files. Everything I wrote is in this
folder. I changed nothing outside it.

## Short verdict
- All three round-1 blocking issues are fixed, and fixed correctly.
- I found no new blocking issue. The repair broke nothing that I could find.
- Every number in the RESULT tables recomputes from the JSONL. The only difference is one exact rounding tie.
- 93 of 93 rerun rows match bit for bit. They include every primary arm on every task and the repaired rows.
- Every mark follows the pre-registered rule. No primary (mlp64) mark changed in the repair.

## 1. What I reproduced
Scripts and logs in this folder. Every log ends with `EXIT=0`.

**Recomputation** (`recompute.py`, `recompute.log`). Own code. No `t2_*` import. Picks use exact fractions.
Parameters and MACs come from my own closed formulas. Bootstrap: `common.paired_ci`.
- 569 checks, covering 1,565 numbers and conditions. 1 difference, a rounding tie (section 2).
- Covered:
  - all picks: base recipes, stage 1, stage 2 per arm, capacity lr, configuration and recipes;
  - all 40 rows of the section 5 cost table, the 6 capacity rows, and the 8 rows of the section 2 matching table;
  - all 52 paired comparisons of sections 3, 4a and 4b, with their marks (HT5, HT6, HT6b, plain-same, both
    archs, both seed sets), plus HT7 and the exploratory section 4f;
  - the sensitivity and pooled lines (4e);
  - the frontier table (12 rows x 9 numbers), the best-plain lines, and the 3/12 counts;
  - the stage-1 tables (4d), the section 6 counts (per run), and the section 2 checks and ratio ranges;
  - the repair tables: v0 numbers from `results/superseded/*_r1_flopdepth.jsonl`, the r1 numbers, and the
    control-minus-control lines;
  - the supersede counts: r1 14 files, 1,816 rows, 1,154 carried back, 662 superseded (584 check, 36 stage-2,
    20 final, 20 fresh, 2 pick). v1: 15 files, 3,119 rows, 2,256 carried back, 863 superseded (782 run,
    81 pick). Carried-back lines are byte-identical and lead each current file;
  - the 5 picks the v1 tie rule flips, and the v1 digits2 loop `mlp_24_T2`.
- Integrity: 0 error rows. Tuning rows never read test and use seeds 100-102 only. One test read per (arm, seed)
  in every final, fresh, capacity-final and exploratory phase. 239 diverged rows, all with non-finite
  predictions and all scored at chance. No non-diverged row has non-finite predictions.
- Code identity of the current `t2_lib.py`, `t2_run.py`, `tcommon.py`, `common.py` is `a9fb252814f7e06d`, the
  identity in all r1 rows. The frozen-file hashes equal the RESULT's. `test_tcommon.py` passes
  (`test_tcommon.log`). All 64 shard logs end with `EXIT=0` (18 from r1).

**Reruns from scratch** (`rerun.py`, `run2.sh`, `rerun_repro_s*.jsonl`, `rerun_summary.log`). My own training
loop on the frozen `common.MLP`, `common.Batches`, `common.loss_fn` and `tcommon.Looped`, with my own accuracy
function.
- 83 runs, 93 rows. **93/93 identical bit for bit** (val, train, test, divergence step, parameters, MACs).
- The sample:
  - every primary arm (loop, plain-same, plain-param, plain-flop, plain-train) on every task, mlp64, final
    seeds 2 and 7; plus seeds 0 and 5 for the repaired 13 x 64 control (42 runs);
  - mlp64 fresh: the diverged planted loop (seed 16), the 13 x 64 control (seeds 11, 16), global loop and
    plain-train (seed 13);
  - mlp32: the repaired 11 x 32 control (final seeds 3, 8; fresh 12, 17); the B2 planted fresh arms (all five
    arms at seed 14, two at seed 18); the collapsed global 11 x 32 runs (seeds 9 and 15);
  - tuning rows: the repaired stage-2 grids (3 runs each of 13 x 64 and 11 x 32, with the 2,000-step point
    inside the 4,000-step run), the late-diverging global stage-2 loop, 6 stage-1 rows (2 diverged), a base
    recipe run, the exploratory 7 x 64 (2 stage-2, 2 final), 3 capacity runs, 2 frontier runs.
- 10 rerun rows diverged, each at the recorded step (for example step 17, step 3,487, step 11).
- The reference rows carry all three builder code identities: 46 rows `023fa22e`, 12 `b0173401`, 35 `a9fb2528`.
- Cross-check with round 1 (`cross_r1.py`): the builder's 124 r1 control rows equal the round-1 reviewer's
  independent rows field by field (124/124).

**Structural SPEC checks** (`spec_checks.py`, 25 checks, all pass). Frontier grid (7 widths x 5 depths, loops
on widths 16/32/64, seeds 0-4, base recipe). Capacity grids complete. Identical stage-2 grids for the loop and
all controls. plain-same equal for rep and +1 for add. No duplicate pick rows; pick rows agree with run rows.

## 2. Mismatches
- None beyond rounding.
- One rounding tie. HT7 text: plain mlp32 at N = 4000, lr 0.01, "95.42%". The exact value is
  (3763 + 3848 + 3840) / 12000 = 95.425%. The builder's float32 mean prints 95.42; exact arithmetic prints 95.43.
  No change needed.

## 3. The round-1 blocking issues: status

### B1 (FLOP control for i = 1): fixed
- `t2_lib.depth_flop_closest` returns the formula depth for i >= 2 and the MAC-closest depth for i = 1. My
  formulas agree for all 576 check rows: 432/432 i >= 2 configurations exact; picks 13 x 64 (ratio 1.010) and
  11 x 32 (ratio 1.000).
- Only the affected rows were superseded: plain-flop rows of mlp64 planted and mlp32 digits10, the check file,
  and 2 pick rows. The loop rows in the superseded files equal the current ones.
- Both new controls got the full stage-2 grid on the tuning seeds and a val pick by the same rule. 13 x 64: 0.01/4000,
  88.30 (next best 0.03/4000, 88.28). 11 x 32: 0.01/2000, 93.96 (exact tie with 0.01/4000; ties go to fewer steps).
- Numbers: mlp64 planted HT6 +2.55 [+1.53, +3.50] 9/10 WORKS, fresh -2.76 [-11.05, +1.88] 8/10 UNCLEAR. mlp32
  digits10 HT6 +2.89 [+1.92, +3.78] 10/10 WORKS, fresh +1.69 [+0.97, +2.36] 9/10 WORKS. All recompute; all rerun
  rows match.
- Deviation 12 lists the change. The wrong sentence about digits10 is corrected. The v0 numbers are kept and
  labelled.

### B2 (fresh-seed check for a secondary WORKS): fixed
- The trigger now covers every marked comparison, plain-same included. I count 13 triggered cells (7 mlp64,
  6 mlp32). All 13 have complete fresh runs of both arms on seeds 10-19.
- mlp32 planted was rerun with all five arms on seeds 10-19: 50 runs, 0 failed. loop - plain-same +0.07
  [-0.49, +0.64] 4/10 UNCLEAR. The other three planted fresh cells are labelled descriptive. All recompute.

### B3 (divergence count): fixed
- Counted per run: stage-2 diverged runs loop 6/7, plain-flop 5/5, plain-param 3/1, plain-same 2/1. Total 30,
  all at lr 0.1. One run (mlp64 global loop, lr 0.1, seed 100) diverged after its 2,000-step row (step 3,487).
- On the v0 rows the per-run total is 28. Its one lr-0.03 divergence was the superseded 17 x 64 control.
- Collapse counts are now taken at the last step: stage 1 45 (32 + 13), stage 2 20, recipe 3, capacity tuning
  20 (3 + 1 + 16; by lr 1/3/16), final 1, fresh 1, frontier 1. All recompute.

The ten round-1 non-blocking items are applied as the RESULT says. The 7 x 64 numbers (section 4f) equal the
round-1 reviewer's.

## 4. BLOCKING issues
None. I found nothing that changes a verdict, a reported number beyond rounding, or a stated conclusion.

## 5. Checks against the SPEC (all fine)
- **Parameter matching.** plain-param follows round(path parameters / (w^2 + w)). It is within 5% for every
  configuration on the 64-input tasks. On the 20-input tasks the 24 configurations with i = 1 and lin or mlp
  fail, for both archs. No whole number of width-w layers can match them. The planted mlp64 pick is 5.5% short
  (22,209 vs 23,509). This is listed (deviation 4), and section 4f tests a bigger net.
- **MAC matching.** Exact (ratio 1.000) for every i >= 2 configuration. For i = 1 the MAC-closest depth gives the
  ratio ranges stated in section 2. For the 8 picks the ratios are as in the section 2 table.
- **Training-compute matching.** plain-train steps = round(loop steps x loop MACs / plain-param MACs) at the loop's
  lr, for all 8 cells (for example 9,161 = round(4000 x 49,984 / 21,824)).
- **Two-stage selection.** Stage 1 ran every configuration at the task's base recipe (checked row by row). Stage 2
  used the identical grid (3 lr x 2 steps x 3 tuning seeds) for the loop and all three controls. Every final and
  fresh row uses the val pick of its arm. Test was never read in a tuning phase.
- **Frontier.** As specified. Its "best plain" is chosen on test means and is labelled so.
- **Capacity.** Selection by train accuracy on the tuning seeds only, 10,000 steps, lr grid {0.01, 0.03, 0.1} for
  the loop and both controls.
- **Divergence handling.** As in section 0: diverged runs were scored at chance because their predictions were
  non-finite.
- **Marks.** Every WORKS, FAILS and UNCLEAR in the RESULT follows the rule. Fresh-seed results are reported next to
  every WORKS on seeds 0-9.

## 6. Attempts to break the main claims (diagnostics, tuning seeds, val only, no test read)
Records: `rerun_extra_s*.jsonl` (45 runs). Summary: `rerun_summary.log`.
- **Grid edge, 13 x 64 control (X1).** It picked the grid corner 0.01/4000 (88.30). Off the grid it reaches at most
  88.59 (lr 0.01, 6,000 steps). Other cells: 87.70 at 8,000 steps; 87.71 and 88.48 at lr 0.003 (4,000 and 8,000).
  The loop has 90.90. So the grid edge does not explain HT6 planted.
- **Grid edge, 11 x 32 control (X2).** It picked the lowest lr, 0.01 (93.96). Lower lr is worse: 89.23 / 88.95 /
  88.86 at lr 0.003, and 87.00-87.28 at lr 0.001 (2,000 / 4,000 / 8,000 steps). Train accuracy is 99.97-100% in
  every cell. So the grid edge does not explain mlp32 digits10 HT6. This fits the builder's untested trainability
  hypothesis.
- **Tuning budget, planted (X3).** The loop arm had a 96-way configuration search on val; the controls had none. I
  gave plain nets of widths 16 and 32 (depths 1, 2, 3, 5) and 64 (depths 1, 2, 3) the planted base recipe
  (11 nets). Best: 16 x 5 at 89.27.
  The loop's tuning value is 90.90 (inflated by its 96-way pick; its final-seed val mean is 90.64). So a small
  architecture search for plain nets does not close the gap on val. This agrees with the frontier section.
- **HT6b decomposition.** Per seed, HT6b = HT5 + (plain-param - plain-train). That second term, on test:
  - planted, seeds 0-9: +1.34 [+0.78, +1.91] 9/10. Fresh: +0.87 [+0.20, +1.63] 7/10.
  - global, seeds 0-9: +0.22 [-0.11, +0.53] 7/10. Fresh: +0.46 [-0.07, +0.86] 9/10.
  - The compute-matched plain net trains longer and reaches higher train accuracy (+1.3 to +2.9 points), but
    lower test accuracy.
  - So most of the fresh global HT6b margin (+0.66) comes from the control's own loss from longer training. The
    loop's margin over the val-tuned plain net there is +0.19 (UNCLEAR). This is arithmetic from the records,
    not a new test (`decompose.log`).
  - The RESULT states this as a hypothesis. That is correct, but the decomposition could be stated as a fact
    (wording item 1 below).

## 7. Non-blocking issues and suggested wording
1. Section 3, HT6b. The text "Hypothesis (not tested): part of this gap is overfitting" could add the measured
   decomposition. Suggested: "On fresh seeds the val-tuned plain net beats the compute-matched one by +0.46
   [-0.07, +0.86]; the loop beats the val-tuned one by +0.19 (UNCLEAR). So most of the HT6b margin is the control's
   own loss from longer training." The same applies to planted (+1.34 [+0.78, +1.91] on seeds 0-9).
2. Section 2: "55 of 55 frontier runs of width 64" are 55 matched (frontier, final) pairs from 45 distinct
   frontier runs. Some frontier nets match two final arms, for example plain-same and plain-param. Suggested:
   "55 of 55 matching (frontier, final) row pairs (45 frontier runs)".
3. Repair section, "Verdicts unchanged": "all mlp32 marks except mlp32 digits10 HT6 fresh" should also say that the
   four mlp32 planted fresh cells are new in r1 (they had no v0 value).
4. `results/t2_picks.jsonl` has no `fresh_recipe` rows for the v0 fresh phases (mlp64 planted and global, mlp32
   global and digits10). They were in the v1 picks file, which was superseded whole and not rewritten. The
   analysis recomputes picks from the run rows, and every fresh row uses the current pick (checked). This is
   record keeping only. One sentence in the Files section would do.
5. Optional robustness lines for section 3 or 8, from section 6 above: the grid edge does not explain HT6
   planted (13 x 64 best off-grid val 88.59 against the loop's 90.90). A lower lr makes the 11 x 32 control worse.
6. HT7 "95.42%" is an exact half (95.425%). Either rounding is fine.

## 8. Files in this folder
- `recompute.py`, `recompute.log`: the independent recomputation (569 checks).
- `rerun.py`, `run2.sh`, `rerun_repro_s{0,1}.jsonl`, `rerun_repro_s{0,1}.log`, `run2_repro.log`: the 83 bit-exact
  reruns. Code identity of `rerun.py`: `b813f988b951c745`. X3 was appended later, so its rows carry `27092b14c33363e5`.
- `rerun_extra_s{0,1}.jsonl`: diagnostics X1, X2, X3 (45 runs, 63 rows, no test read).
  `rerun_extra_s*.log` hold only the second launch (X3); the rows of both launches are in the JSONL.
  `run2_extra.log`, `run2_extra2.log`.
- `rerun_summary.log`: rerun and diagnostic summary.
- `spec_checks.py`, `spec_checks.log`: structural SPEC checks (25, all pass).
- `cross_r1.py`, `cross_r1.log`: the builder's r1 rows against the round-1 reviewer's rows (124/124).
- `decompose.py`, `decompose.log`: the HT6b decomposition.
- `test_tcommon.log`: the frozen tests (ALL PASS).
