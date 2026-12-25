# Review of RESULT_T1.md, round 1 (T1_r1)

Reviewer: independent agent, 2026-12-24. CPU only, at most 2 Python processes. I wrote files only in this
folder. I did not edit the builder's code, results or RESULT.

## Verdict
RESULT_T1.md is right. I found no blocking issue. Every number in its tables matches my own recomputation
from the JSONL records. A stratified sample of runs reproduces bit for bit from scratch. Every verdict word
follows the pre-registered marks. Some wording should be qualified (below).

## 1. What I reproduced
- **Recomputation** (`recompute.py`, output `recompute.log`). It does not import `t1_lib` or `t1_analyze`.
  I rewrote the selection, the controls, the paired comparisons, the HT1 statistics, the full table, the
  costs and the divergence counts from SPEC.md.
  - Table cells compared automatically against RESULT_T1.md: **628 equal, 0 different**. This covers the
    picks table, 3.1-3.4 (all three tables), 4.1-4.4, and the 44-row cost table.
  - About 130 numbers in the text checked by hand against my output: record counts and code identities,
    section 2 checks, base accuracies, the 4.2 sensitivity line, 4.5, section 5 text (base costs, zero-shot
    MAC ranges, selection compute), section 6 divergences, section 8. All equal.
  - Current code identities equal the stored ones (t1_base b52d47519751a474, t1_zs 9a11c64336fd4086,
    t1_run 1af8eb9384887f93). Every builder worker log ends with `exit_code=0`. `test_tcommon.py`: ALL PASS.
- **Reruns from scratch** (`rerun.py`, records `rerun_w0.jsonl`, `rerun_w1.jsonl`, summary
  `summarize_rerun.log`). My own code: bases retrained with `common.sgd_steps`, arms built from the SPEC
  with the frozen `tcommon` classes, fine-tuned with `common.sgd_steps`.
  - 32 base nets retrained from init: weights bit-identical to the cached `.pt` files 32/32; val 32/32 and
    test 21/21 equal to the records.
  - 91 fine-tuning runs: val 91/91 and test 91/91 bit-identical. Params, trainable count and MACs 91/91
    equal. The sample has every mlp64 arm (ft-loop, ft-noloop, ft-adapter, ft-deeper, ft-loop-random,
    lo-loop, lo-adapter) on every task with 2 final seeds (56 runs); ft-loop and ft-noloop on mlp32 and
    res64, 1 seed per task (16); 9 stage-1 rows; 5 stage-2 rows; 5 full-table rows. It includes 4 runs the
    builder recorded as diverged; all 4 diverge again and score chance.
  - 352 zero-shot evaluations (all 88 configurations for mlp64 planted s0, mlp64 digits10 s3, res64 global
    s1, mlp32 digits2 s4): val and test 352/352 equal. The fixed-point ratio, computed by hand from
    `tcommon.phi`, is exactly equal in all 352.

## 2. Mismatches
None beyond rounding.

My first pass flagged two picks. Both were tie-detection errors in my script, not in the builder's work.
mlp64 digits2 base recipe: 0.03/2000, 0.03/4000, 0.1/2000 and 0.1/4000 all have 1053 of 1077 correct val
predictions. mlp32 digits10 stage 1: lin (1,5) T=3 and mlp (1,5) T=3 both have 1031 of 1077. Float32 noise
makes their means differ in the 8th decimal. The builder rounds to 7 decimals, which finds these true ties.
Its documented tie rules then pick 0.03/2000 and lin (1,5) T=3. I confirm both picks.

## 3. Implementation against the SPEC (all checked; all hold)
- Function preservation: val0 = base val in 5,748/5,748 zero-path runs. In my 74 rerun zero-path runs the
  step-0 logits equal the base logits exactly (max abs difference 0). Rep and random-path arms start away
  from the base (min max-logit difference 11.9).
- ft-adapter: the picked loop's j; kind = the loop's variant, lin for rep/add. ft-deeper:
  n_new = (T-1)(j-i+1+p), inserted after j. Its MACs equal the loop's for all four mlp64 picks (25,920;
  34,112; 36,928; 29,312). ft-loop-random: the picked lin/mlp loop with a random path, or rep with the same
  (i, j, T) for a rep/add pick. All stage-2 and final configurations equal my SPEC-derived controls.
- The random path stays frozen: bit-identical after training in 3/3 mlp-path reruns. The base stays frozen
  in lo- arms: 20/20.
- Same fine-tuning stream for every arm: `Batches(n, 64, 1000 + s)` in all 6,856 fine-tuning rows. Every
  row uses its picked base recipe. Its base_val equals the base net's record.
- Selection uses val on tuning seeds only. Stage-1 and stage-2 rows have seeds {100, 101, 102} and no test
  value. The base-recipe grid rows have no test value. My own stage-1 and stage-2 picks equal the
  builder's for all 12 (arch, task) and all arms. Final rows use exactly those picks.
- The full 64-configuration table is not used for selection. `t1_run.py final` reads only t1_s1 and t1_s2.
  The full table was written 10:32-10:48, after every final row (last at 10:31:59).
- Zero-shot: rep, add with alpha = 1, lin/mlp with a random path. 10 seeds per cell. Drops are paired with
  each seed's own base test accuracy. HURTS uses mean >= 0.5 and a CI that excludes 0, as in the SPEC.
- Verdict words: my mark function reproduces every WORKS/FAILS/UNCLEAR in the RESULT.
- mlp32 and res64 are reported honestly. The mlp32 digits10 seed-2 divergence (step 161, lr 0.03) is
  scored as chance per the SPEC, with a labelled sensitivity line.

## 4. Attempts to break the main claims (extra runs and analyses in this folder)
1. **HT3 under the other reading of "j and kind picked the same way"** (`alt_lo_adapter.py`, records
   `alt_lo_adapter_w*.jsonl`). The builder gave lo-adapter its own 8-configuration stage-1 search
   (deviation 1). The other reading takes the lo-loop pick's j and kind, as T1.3 does for ft-adapter. That
   gives j=5 lin on global, digits2 and digits10; planted is unchanged (j=2 mlp). I ran stage 2 on the
   tuning seeds, then the 10 final seeds:
   - global: lo-loop - adapter = **+0.32 [+0.18, +0.45] 9/10, FAILS** (builder: -0.49, FAILS);
   - digits2: -0.06 [-0.14, +0.00] 0/10, FAILS; digits10: -0.08 [-0.17, +0.00] 0/10, FAILS.
   The verdicts do not change. On global the sign flips: the loop beats the adapter attached at layer 5,
   but stays under the +0.5 bar.
2. **HT1 (b), the T trend** (`ht1_alternatives.py`, `ht1_alternatives.log`). The builder counts
   Spearman(T, drop) > 0 over the 4 cell means per (variant, pair). Over the 40 per-seed points instead,
   the counts are 8/12 (planted), 9/12 (global), 10/12 (digits2), 12/12 (digits10). Then (b) holds on all
   four tasks, not just the two digits tasks. The builder's (c) uses per-seed points, so the two choices
   are not consistent. Also, mlp64 rep drops are already near chance from T = 2 on planted and global
   (mean drops 31.6-41.2 points; the gap from base to chance is 38.2 and 38.7 points), so the T trend
   there is mostly noise at a floor.
3. **HT1 (c), ratio vs drop**. On planted and global the pooled +0.89 / +0.90 mostly reflects rep against
   add. At T = 2, rep has mean ratio 1.00 / 1.01 and mean drop 37.9 / 40.7; add has 0.45 / 0.45 and
   2.8 / 3.4. Within one variant, Spearman is planted rep +0.67, add +0.41; global +0.59, +0.71; digits2
   +0.57, +0.29; digits10 +0.12, +0.62. Pooling all T (n = 480) gives +0.82, +0.87, +0.08, +0.10, the same
   held / not held pattern as the builder's.
4. HT2: no reading I tried changes it. In the descriptive full table no configuration reaches a +0.5 mean
   on any task (best +0.41). So another tie-broken stage-1 pick is very unlikely to reach WORKS.

## 5. Blocking issues
None.

## 6. Non-blocking issues and suggested wording fixes
1. HT4 on planted and global is untested, not failed. The RESULT explains this in 3.3. But the Summary
   ("FAILS on three tasks") and the builder's key finding ("FAIL on planted, global and digits2") count
   them as FAILS. Suggested: "HT4 FAILS on digits2 and is UNCLEAR on digits10. On planted and global the
   SPEC's control is the same model (d = 0 by construction), so HT4 is untested there."
2. HT3: add one sentence. "With the adapter at the lo-loop's j and kind (the other reading of SPEC T1.4),
   the verdicts are unchanged; on global the loop is then ahead, +0.32 [+0.18, +0.45]."
3. HT1 (b): add the per-seed counts (8/12, 9/12, 10/12, 12/12) and the floor effect of rep. Say that (b)
   on planted and global depends on how "Spearman(T, drop) for most pairs" is computed.
4. HT1 (c): say that on planted and global the pooled correlation is mainly the rep-vs-add contrast, and
   give the within-variant values.
5. Section 3, tie text: "the 5 best digits2 configurations all have 0.9786" is true but understates it.
   8 of 64 ft-loop configurations tie at 0.9786 on digits2 (all mlp with j = 5), and 10 of 64 tie at 0.9619
   on digits10. lo-loop: 10 and 8 tied; lo-adapter: all 8 tied on digits2, 2 on digits10.
6. The builder's JSON summary (not the RESULT) has two loose phrases. "Mean drop 36-52 points on planted,
   global and digits2" for rep should be 32-52 (global rep T=3 is 31.6). "res64 was hurt more by add loops
   at T >= 3" holds on planted and global only; on digits res64 is hurt less.
7. I cannot verify the claim that the HT1 (b)/(c) operationalisation was fixed before the HT1 numbers were
   seen. `t1_analyze.py` was last modified at 10:44, after the zero-shot rows (09:51-09:53). This is not
   evidence of a problem, but the claim cannot be checked from the files.
8. Limits the builder already states, which I confirm. On digits, fine-tuning hardly moves the base, so
   HT2-HT4 there are weak tests. The loop arms got a 64-configuration stage-1 search and the ft controls
   did not, which favours the loop.

## 7. Files
`recompute.py` / `recompute.log` (independent recomputation and cell-by-cell comparison);
`rerun.py`, `rerun_w0.jsonl`, `rerun_w1.jsonl`, `summarize_rerun.py`, `summarize_rerun.log` (reruns);
`alt_lo_adapter.py`, `alt_lo_adapter_w0.jsonl`, `alt_lo_adapter_w1.jsonl` (HT3 sensitivity);
`ht1_alternatives.py` / `ht1_alternatives.log` (HT1 operationalisations); worker logs in `logs/` (all end
with `exit_code=0`).
