# Review of RESULT_T2.md, round 1

Reviewer for group T2, 2026-12-24. I checked the RESULT against `SPEC.md` T2 and section 0, the builder's
scripts (`code/t2_*.py`) and every T2 JSONL file. Everything I ran is in this folder. I wrote nothing outside it.

## Short verdict
- The records support the numbers. Almost every number in the RESULT recomputes exactly. 496 of 496 rerun rows
  match bit for bit.
- Every primary-arch (mlp64) mark in the RESULT follows the pre-registered rule from the records. The
  primary verdicts stand: HT5, HT6, HT6b on seeds 0-9 and 10-19, and HT7.
- 3 blocking issues. None changes a primary-arch mark.
  1. The FLOP control for i = 1 picks does not follow the SPEC. The fix changes the reported HT6 numbers
     for mlp64 planted, but not their marks. It turns the mlp32 digits10 fresh-seed HT6 result from
     UNCLEAR into WORKS.
  2. A secondary WORKS (mlp32 planted, loop - plain-same) was never checked on fresh seeds. On fresh seeds
     it is UNCLEAR.
  3. One count in section 6 is wrong.

## 1. What I reproduced
Scripts and logs: `recompute.py` (`recompute.log`), `rerun.py` with `run2.sh` (`rerun_*.jsonl`, `rerun_*.log`),
`check_sharing.py` (`check_sharing.log`), and `analyze_extra.py` (`analyze_extra.log`). Every log ends with
EXIT=0. Code identity of `rerun.py`: `671c9a96d360530b` for the reproduction rows and `d59002bc09243015` for
the extra rows. Only the extra job list (E5, E6) was added in between.

**Recomputation from the JSONL (own code, no t2_* imports).** 1,434 checks against RESULT numbers and SPEC
conditions.
- Picks were recomputed with exact fractions (accuracy x split size), so ties are exact:
  - base recipes;
  - stage-1 picks: all 8, with mean val;
  - stage-2 picks for every arm;
  - capacity lr, picks and recipes.
  All match.
- Recomputed tables, all matching:
  - all 40 + 6 rows of section 5: net, lr, steps, parameters, MACs, training MACs, test mean and sd, diverged;
  - all 46 paired comparisons, with their marks: HT5, HT6, HT6b and plain-same on both archs and both seed
    sets, and HT7;
  - the sensitivity and pooled lines;
  - the frontier table (12 rows x 8 numbers) and the best-plain lines;
  - the stage-1 divergence table and the means by T;
  - the matching tables.
- I counted parameters and MACs with my own formulas. They agree with every recorded row.
- Superseded files: 15 files and 3,119 rows. 2,256 rows were carried back byte-identical and 863 were
  superseded. Matches the RESULT.
- 1 number is wrong and 2 counts are incomplete (section 2 below).

**Reruns from scratch.** My own training loop, built on the frozen `common.MLP`, `tcommon.Looped` and
`common.Batches`, with my own accuracy function.
- 483 training runs, 496 rows. **496/496 identical bit for bit**: val, train, test, divergence step,
  parameters, MACs.
- The sample:
  - all 200 mlp64 final rows (every primary arm, every task, all 10 seeds);
  - all 100 mlp64 fresh rows;
  - all 60 capacity final rows;
  - 59 mlp32 final and fresh rows (at least 2 seeds per arm per task, plus the failed global plain-flop seeds);
  - 23 stage-1 rows, 10 stage-2 runs (20 rows), 3 recipe runs (6 rows), 7 capacity tuning runs and
    12 frontier runs.
- 11 of the rerun rows diverged, and each diverged at the same step as in the original. Examples: the fresh
  planted loop seed 16 at step 17, and the global stage-2 loop at step 3,487.
- The rows carry both builder code identities: 421 rows of `023fa22e` and 75 rows of `b0173401`. All
  reproduce. This supports the claim that only the pick functions changed.

**Other checks.**
- A separate 2,000-step run equals the 2,000-step row read inside a 4,000-step run (3/3, one of which diverged
  later).
- Stage-2 loop rows equal the stage-1 rows (12/12).
- The width-64 frontier rows equal the final rows (55/55).
- All 46 shard logs end with EXIT=0.
- The frozen-file hashes match the RESULT.

**SPEC conditions verified from the records.**
- Seeds and test reads:
  - tuning rows use seeds 100-102 only and never read test (`test` is null in every tuning phase);
  - final rows use seeds 0-9, fresh rows 10-19, frontier rows 0-4;
  - there is one test read per (task, arm, seed).
- Grids and configurations:
  - stage 1 ran at the base recipe;
  - the stage-2 grid (lr x steps x seeds) is identical for the loop and all three controls;
  - the plain-train steps follow round(loop steps x loop MACs / plain-param MACs).
- Capacity selection uses train accuracy on the tuning seeds only.
- Divergences:
  - 229 diverged rows, all with non-finite predictions and all scored at chance;
  - 0 rows have non-finite predictions without the diverged flag.
- Fresh seeds were run for every task with a HT5/HT6/HT6b WORKS on seeds 0-9.
- Every mark follows the rule (WORKS: mean >= +0.5 and lo > 0; FAILS: hi < +0.5).

## 2. Mismatches
1. Section 6: "Stage-2 runs diverged ... loop 5 / 7". mlp64 has **6** diverged loop runs, not 5.
   - Global loop, lr 0.1, seed 100 diverged at step 3,487, after its 2,000-step row.
   - `t2_analyze.s_divergence` counts only the first row of each run, so it misses divergences after
     step 2,000.
   - The RESULT is also internally inconsistent: its per-arm list sums to 27, but it says 28. 28 is right
     (27 at lr 0.1, 1 at lr 0.03).
2. Omission. Final mlp32 global plain-flop seed 9 collapsed (train 50.6%, test 49.9%, finite loss). Section 6
   does not list it. Section 6 mentions the fresh collapse (seed 15) only.
3. Definition, not an error. "19 in the capacity tuning grids" counts cap-recipe (3) and cap-stage2 (16). The
   1 collapse in cap-stage1 is not reported anywhere in the RESULT.

## 3. BLOCKING issues

### B1. The FLOP control for i = 1 does not follow the SPEC ("for i = 1 the closest depth")
- What the SPEC says. `sc-plain-flop` uses 5 + (T-1)(j-i+1+p) layers, "MAC-matched for i >= 2; for i = 1 the
  closest depth, MACs reported".
- What the builder did. The builder used the formula depth for i = 1 too, and does not list this as a
  deviation. Two picks have i = 1 with an input width different from w:
  - mlp64 planted `mlp_12_T4`: formula 17 x 64, MAC ratio 1.338. The MAC-closest depth is 13 x 64, ratio 1.010.
  - mlp32 digits10 `lin_13_T2`: formula 9 x 32, ratio 0.838. The MAC-closest depth is 11 x 32, ratio 1.000,
    an exact match.
- My test (E1). I gave each MAC-closest control the same stage-2 grid on the tuning seeds, picked on val with
  the same tie rule, then ran seeds 0-19. The loop rows are the builder's (reproduced bit-exact).

| cell | control | pick | loop - control, seeds 0-9 | fresh 10-19 |
|---|---|---|---|---|
| mlp64 planted (HT6) | builder 17 x 64 | 0.01/4000 | +2.01 [+1.21, +2.75] 8/10 WORKS | -2.78 [-10.82, +1.77] UNCLEAR |
| mlp64 planted (HT6) | SPEC 13 x 64 | 0.01/4000 (val 88.30) | +2.55 [+1.53, +3.50] 9/10 WORKS | -2.76 [-11.05, +1.88] 8/10 UNCLEAR |
| mlp32 digits10 (HT6) | builder 9 x 32 | 0.03/4000 | +0.78 [+0.14, +1.53] WORKS | +0.14 [-0.50, +0.83] UNCLEAR |
| mlp32 digits10 (HT6) | SPEC 11 x 32 | 0.01/2000 (val 93.96) | +2.89 [+1.92, +3.78] 10/10 WORKS | **+1.69 [+0.97, +2.36] 9/10 WORKS** |

- Effect.
  - The primary-arch HT6 planted marks are unchanged, but the reported numbers (+2.01, -2.78) come from a
    control that is not the SPEC's.
  - On mlp32 digits10, HT6 holds on fresh seeds. So the RESULT sentence "The digits10 WORKS marks (HT5, HT6,
    HT6b) did not hold on fresh seeds" is wrong for HT6 under the SPEC control. The same applies to the
    builder's summary line.
- Likely reason (hypothesis, not tested). The 11 x 32 plain net trains badly with SGD at lr 0.03: val 77% at
  2,000 steps and 65% at 4,000. The loop's win here is a trainability gap of a deep, narrow plain net. It is
  not a capacity effect.
- Fix. Use the MAC-closest depth for these two cells and report both controls, or list the deviation and give
  these numbers. Data: `rerun_extra_s*.jsonl` and `rerun_extra2_s*.jsonl`, labels `E1_*`.

### B2. A secondary WORKS was reported without the fresh-seed check the SPEC requires
- The SPEC says: "If anything WORKS on the standard tasks, check it on fresh seeds 10-19 before reporting it
  as a result."
- Section 4b reports mlp32 planted loop - plain-same as **WORKS**: +0.62 [+0.27, +1.00]. It has no fresh run.
  The builder's trigger only looked at HT5, HT6 and HT6b. Deviation 10 says fresh seeds were run "for the
  mlp32 WORKS cells". That is incomplete.
- My check (E5) uses the same nets and recipes: loop `mlp_35_T2` and the 5 x 32 net, both at 0.01/2000, seeds
  10-19. Result: **+0.07 [-0.49, +0.64] 4/10, UNCLEAR**, with 0 divergences.
- Fix. Write "WORKS on seeds 0-9; UNCLEAR on fresh seeds" and add this row.

### B3. Wrong count in section 6
- The mlp64 stage-2 loop divergences are 6, not 5 (mismatch 1 above).
- Fix. Change the number. Count a run as diverged if any of its rows diverged, and take collapses at the run's
  last step.

## 4. Non-blocking issues and suggested wording
1. **mlp32 global HT6.**
   - The 11 x 32 control failed in **5 of 10** runs on seeds 0-9 (4 diverged, seed 9 collapsed). It failed in
     3 of 10 on fresh seeds (2 diverged, seed 15 collapsed). The RESULT says 4 and 2.
   - The sensitivity line "+6.66 [-0.60, +20.13] 3/6" still includes seed 9, where d = +39.9.
   - Dropping every failed control run gives +0.02 [-0.86, +0.90] 2/5 on seeds 0-9 and -0.19 [-0.70, +0.32]
     3/7 on fresh seeds.
   - This supports the builder's reading more strongly. Suggested wording: "5 of 10 control runs failed
     (4 diverged, 1 collapsed)".
2. **The 5.5% parameter shortfall of planted plain-param does not explain HT5 (E2).**
   - I tested a 7 x 64 plain net, which has 12% MORE parameters than the loop (26,369 vs 23,509). It got the
     same stage-2 grid and picked 0.01/4000 (val 88.12).
   - Loop - 7 x 64: +2.81 [+2.35, +3.28] 10/10 on seeds 0-9. On fresh seeds: -2.43 UNCLEAR, or
     +1.46 [+0.56, +2.29] 8/9 without seed 16.
   - Worth one line in the RESULT as a robustness check.
3. **Grid edge does not explain any gap (E3, E4, tuning seeds, val only).**
   - Planted plain-param off the grid: 0.01/6000 88.26, 0.01/8000 87.88, 0.03/6000 88.26, 0.03/8000 86.79.
     All are below its on-grid pick (88.63) and the loop's (90.90). The loop off the grid reaches 90.02 at
     most.
   - Global at lr 0.2: plain 88.57 at 1,000 steps, against the loop's 89.82 on the grid. The loop diverged in
     2 of 3 runs at lr 0.2.
   - Capacity at N = 4000, lr 0.003: loop 89.90% and plain 95.33% train. Below the grid the loop gets worse,
     so HT7 is not a grid-edge effect.
4. **Planted loop divergence rate (E6).** At its picked recipe the loop diverged in 1 of 20 runs on extra
   seeds 20-39 (at step 3,478, test not read). Over seeds 0-39 that is 2 of 40. The fresh-seed UNCLEAR for
   planted rests on one such event. The RESULT handles it correctly under the SPEC.
5. **"Loops were harder to train."**
   - Stage 1 ran every loop at the plain net's tuned recipe. On global that is lr 0.1, where 83 of the 131
     divergences happened.
   - Suggest "at the plain base recipe". No plain net was run at those recipes in stage 1 for comparison.
6. **Frontier.**
   - At width 64 the planted loop is only +0.25 above a frontier chosen on test means over 35 nets (5 seeds),
     so that point is in practice a tie.
   - A 16 x 3 plain net (897 parameters, 90.34%) does about as well as the 64-wide loop (90.59%) and better
     than the 64-wide plain controls (88.2-88.7%).
   - So the planted HT5 gain is relative to the 64-wide plain family at this recipe. Suggest one sentence.
     The width-16 loop result (+2.52) is a real descriptive gap.
7. **Deviation 1 wording.**
   - On the current rows, the v1 rule flips 5 picks, not 4. The fifth is the mlp64 digits2 plain-param
     recipe, which is the same net as plain-same for a rep loop.
   - Because the base recipe changed, the v1 digits2 loop was `mlp_24_T2`, not `rep_25_T2`. The quoted v1
     numbers (-0.28 FAILS, +4.92 WORKS) are right, but they refer to `mlp_24_T2`. Say so.
8. **Section 2.** The MAC-ratio sentence omits mlp32 with 20 inputs, where the i = 1 range is 1.069-1.197.
9. **Section 3 HT7.**
   - At N = 2000, lr 0.01 and 0.03 tie at 100%, and the tie went to the lower lr. Say "tied" rather than
     "best".
   - The picked loop's tuning mean (95.85%) is inflated by picking the best of 96 configurations. Its final
     mean is 92.74%.
   - The final comparison itself is clean.
10. **`logs/t2_analyze.log` divergence table.** The recipe and stage-2 collapse counts are taken at step 2,000,
    not at the end of the run. Examples: stage-2 mlp64 loop 2 vs 3, mlp32 plain-same 2 vs 3, recipe mlp32
    2 vs 3. None of these is cited in the RESULT.

## 5. Not issues (checked and fine)
- The parameter-matching rule for i = 1 on 20-input tasks cannot reach 5% with whole layers of width w. The
  RESULT says so.
- The HT6b control runs past its own val optimum by the SPEC's design. The builder states this, and the
  arithmetic supports the stated hypothesis: plain-train is 0.22 points below plain-param on test.
- HT7 at N = 2000 is FAILS by the rule, but it is a ceiling: all 30 runs memorised 100%. The RESULT says so.
- The frontier is descriptive, and its test-chosen best plain net is labelled.
