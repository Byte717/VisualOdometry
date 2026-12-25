# Review E7a_r1: independent check of RESULT_E7a.md (SPEC_E7.md section E7a)

Reviewer: independent. I did not write the code under review. Written 2026-12-24. CPU only, every Python process
ran as `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python`, never more than 2 at once. Nothing installed,
nothing downloaded, nothing written outside `verify/E7a_r1/`. No git command that changes anything.

## Bottom line
- Every number I checked in RESULT_E7a.md matches the records: 750 of 750, with no rounding differences.
- The records reproduce bit for bit. The builder's own code, rerun on 83 nets, gave 1799 of 1799 identical rows.
  My own reimplementation gave identical accuracies on all 1716 compression rows of those nets, and on 40 more nets.
- All seven verdicts follow the pre-registered marks and rules. HA1 is computed as pre-registered.
- I found **no blocking issue**. Nothing I found changes a verdict, a reported number or a main conclusion.
- Some sentences claim more than the data show, and one provenance claim cannot be verified. The weight-decay
  deviation (biases decayed too) is not harmless for the size of the planted and global decay effects. Details and
  suggested wording are in sections 5 and 6.

## 1. What I ran (all in `verify/E7a_r1/`)

| item | how | result |
|---|---|---|
| code identity | `common.code_identity` of the current `e7a_sweep.py`, `common.py`, `e6c_kfac.py`, `e6d_alloc.py` | f55594cf0d711a0d, equal to the `code` field of all 8464 rows. `e7a_sweep.py` was last modified at 09:44:05, before the first row (09:44:09). `common.py`, `e6c_kfac.py` and `e6d_alloc.py` have no uncommitted changes |
| all tables and prose numbers | `recompute.py`: my own loader, loops and Spearman (checked against scipy). It uses `common.paired_ci` for the CIs, as the protocol prescribes. It parses the RESULT tables and compares cell by cell (`logs/recompute.log`) | **750/750 OK, 0 rounding, 0 mismatch** |
| builder's analysis | `e7a_analyze.py` rerun without `--fig`, so nothing is written outside my folder (`logs/e7a_analyze_rerun.log`) | identical to `logs/e7a_analyze.log`, except the figure line and the exit marker |
| builder code rerun | `rerun.py builder`: calls `e7a_sweep.process_net` unchanged on a stratified sample. That is 2 final seeds of every configuration of every task (78 nets) plus 5 extra diverged or collapsed nets: 83 nets in all, 5 of them diverged | **83 net rows + 1716 compression rows, all identical** (ignoring only `t`, `code` and timings) |
| my reimplementation | `rerun.py mine`. My own training loop: SGD(momentum 0.9, coupled L2), K-FAC moments via `retain_grad`, my own matrix square root, energy and stable ranks, R, arms, and a greedy allocator written as "repeatedly take the best next component that fits". It imports only data, model, batches, loss and evaluate from `common.py`. Same 83 nets | accuracies: 83/83 nets (val, test, train) and **1716/1716 compression rows (val and test) identical**. Diverged flags 83/83. Integer energy ranks 78/78. R within 1.1e-13 relative, stable ranks within 4.6e-15. Ranks 1709/1716 identical; the 7 others are explained in section 6, item 10 |
| more nets | `diag_head.py`: digits10 recipe, steps8, w32 and wd0.03, all seeds 0-9 (40 nets), my reimplementation | 120/120 net rows and greedy rho 0.1 rows identical to the records. Adv recomputed: +23.5, +22.9, +38.8, -42.5, as reported |
| wd = 0 equals E6c | `rerun.py wd0check`: `e6c_kfac.train_record`, the builder's `train_record_wd(wd=0)` and my trainer, at the recipe, seeds 0-2, all 3 tasks | weights, biases, W_0, S_h and S_g **bit-equal** in 9/9 nets for both comparisons |
| tuning-stage rows | E7a has no tuning stage. Its recipe comes from E6a's tuning rows (`picked_recipes`). I reran all 18 E6a tuning rows (seeds 100-102, val) with my trainer (`rerun.py tune`) | **18/18 bit-identical**. The val pick gives digits10 0.03/4000, planted 0.03/4000 and global 0.1/2000, as used |

In all, 115 distinct E7a nets out of 390 were rerun from scratch. Every (task, arm, allocation, rho) cell had at least
26 rerun nets. All my background jobs ended with exit 0 (markers at the end of each log).

## 2. Mismatches
None beyond rounding, and no rounding differences either. The figure data (`figures/e7a_adv_vs_R.csv`, 39 rows)
equals my per-configuration means.

## 3. Implementation against the SPEC, item by item
- **Training at wd = 0 equals `e6c_kfac.train_record`.** Verified bit for bit: weights and both K-FAC moments, 9 nets.
  The code reading agrees: same model, batches and hooks; the optimizer is `SGD(..., weight_decay=0.0)`, so torch's
  decay branch is skipped. With wd > 0 the decay is coupled L2 on **all** parameters, biases included. This deviation
  is stated (RESULT section 7, item 1); see section 5 for its effect.
- **Recording window.** The moments cover steps j >= int(0.7 x steps), the last 30% of each configuration's own
  steps. Same as E6c.
- **R and per-layer ratios.** R = sum_l |dW_l|_F^2 / sum_l |W_0,l|_F^2 over all 6 weight matrices, as the SPEC
  defines. rel_dW = |dW_l|_F / |W_0,l|_F. Both agree with the stored per-layer norms in every row, and with my
  independent computation (relative difference 1e-13 at most).
- **Arms.** svd-W = [W]_r, seed+svd-dW = W_0 + [dW]_r, kfac-W = B^-1 [B W A]_r A^-1, seed+kfac-dW =
  W_0 + B^-1 [B dW A]_r A^-1, with A = S_h^1/2 and B = S_g^1/2 (damping 0.01 x mean diagonal). Uniform ranks are
  max(1, round(rho min(m, n))). The budget is the stored values of the uniform arm. Biases are kept and not counted.
  All of this checked in every row: stored = sum r(m + n), leftover = budget - stored, ranks within [1, min(m, n)],
  stored <= budget.
- **Greedy equals E6d.** The builder imports `e6d_alloc.greedy` unchanged. At the recipe, ranks, budget, stored
  values and val/test equal E6d's `kfac-greedy` rows, 30/30 at rho 0.05 and 30/30 at rho 0.1. My differently written
  allocator gives the same ranks wherever the spectra are numerically meaningful. Using cost m + n instead of bytes
  4(m + n) does not change the order: it is the same ratio times 4.
- **HA1.** One point per configuration: 13 per task, recipe counted once. Adv and R are both means over the
  non-diverged seeds. scipy Spearman, then the rule: supported if <= -0.5 in 2 tasks, else contradicted if > 0 in 2
  tasks, else unclear. Recomputed: -0.280, +0.060, +0.610, so **contradicted**. Correct.
- **HA2 and HA3** are computed at `steps8` (8 x recipe steps at the recipe lr) and `wd0.03`. The marks are correct.
  Exact values: HA2 planted mean +2.25, CI [+0.52, +3.99], so WORKS. HA3 planted CI upper -0.14, so FAILS.
  Global HA2 CI [0.000, +0.020] and global HA3 exactly 0, so FAILS. Both global tests are degenerate, as the RESULT
  says.
- **Divergence.** Non-finite weights, biases or moments: 23 nets, all at lr >= 0.1, all with a null training loss.
  They have no compression rows; every other net has exactly 22 compression rows. The 47 collapsed nets are kept, as
  the SPEC rule implies.
- **Use of val and test.** E7a makes no selection: the configurations are fixed by the SPEC. The only upstream
  choice is the E6a recipe, picked on val with tuning seeds 100-102 (reproduced). Test enters only the reported
  accuracies. The post-hoc "collapsed" filter is defined on full **test** accuracy. Defining it on val gives the
  same 47 nets, so this changes nothing (wording fix in section 6).
- **Verdict words** follow the marks everywhere, including all 39 per-configuration marks in section 4.1.

## 4. Confounds and attempts to break the main claims (extra runs, not pre-registered)
1. **Bias decay (deviation 1).** I reran the decay sweep with decay on the weights only (biases not decayed): wd
   1e-3, 1e-2 and 3e-2, seeds 0-9, 3 tasks, 90 nets (`probe_wdweights*.jsonl`, `logs/probe_summary.log`).
   - HA3 is unchanged: FAILS on all three tasks. digits10 -51.1 [-58.1, -45.1]; planted -0.3 [-0.8, +0.2]; global
     +0.0, and all 10 global nets still collapse. So bias decay does not cause the global collapse.
   - HA1 is unchanged: contradicted. With the weights-only decay sweep: -0.280, +0.071, +0.731 (`logs/ha1_variants.log`).
   - But the sizes on planted and global depend strongly on the bias decay. At wd 1e-2, planted goes from -7.1 to
     -0.7 and global from -3.8 to -0.6. At wd 1e-3, planted goes from -3.6 to -2.5 and global from -2.7 to -1.2.
     Adv stays <= 0 everywhere, so "the seed does not pay under decay" survives. The RESULT's numbers for planted
     and global under decay mostly measure a bias-decay effect.
2. **digits10 output layer (10 x 64).** I kept the output layer in full in both greedy arms. The hidden layers share
   the rest of the same budget. All 10 seeds (`logs/diag_head.log`):
   - recipe: Adv +23.5 becomes +17.7 [+14.9, +20.6].
   - steps8: +22.9 becomes +16.0 [+13.1, +19.0].
   - wd0.03: -42.5 becomes -27.8 [-31.4, -24.2].
   - w32: +38.8 becomes +42.5.

   About a quarter of the digits10 advantage at the recipe and at 8 x steps comes from the cheap output layer. The
   marks do not change: HA2 digits10 still WORKS and HA3 still FAILS. The binary tasks have a 1 x 64 output layer,
   so there is no such effect there (my diagnostic gives identical numbers, a sanity check).
3. **Fragility of "contradicted".** The verdict rests on planted at +0.060 (bootstrap [-0.126, +0.181]). It changes
   sign under small changes in the analysis (`logs/recompute.log`, reviewer extras):
   - Recipe entered once per sweep (16 points): -0.269, -0.003, +0.510. That reads "unclear".
   - Steps sweep left out: planted -0.164.

   The builder's reading follows the SPEC text ("one point per configuration") and the task brief ("recipe once").
   So the verdict stands. What is robust in every variant is that HA1 is **not supported**: no task comes near -0.5.
4. **Mixed within-sweep trends.** Spearman(Adv, R) within each sweep (n = 4, recipe included):
   - digits10: steps -0.8, lr -0.8, wd -1.0, width +1.0.
   - planted: steps +1.0, lr -0.8, wd -0.4, width +1.0.
   - global: steps +0.8, lr +1.0, wd +0.2, width -1.0.

   Without the width sweep, digits10 is -0.733. The pooled coefficient mixes opposite one-factor trends. The
   RESULT's descriptive section already says this in words.
5. **What Adv tracks (descriptive, `logs/headroom_check.log`).**
   - Adv tracks the headroom of greedy kfac-W on digits10 (+0.85) and planted (+0.80), but not on global (+0.14).
   - The headroom is unrelated to R on digits10 (+0.04) and planted (+0.06).
   - The seed arm's own loss (full minus seed+kfac-dW greedy) does rise with R on digits10 (+0.51) and planted (+0.26).

   So the seed + update arm itself loses more when W moves further, as the ReLoRA caution predicts. The advantage
   over kfac-W does not shrink, because kfac-W's loss does not follow R. This refines the builder's untested
   "ceiling" hypothesis: the ceiling explains the spread of Adv, not its relation with R.
6. **Global collapse is real.** My reimplementation has no backward hooks, and it reproduces every global steps8 and
   wd0.03 net bit for bit. Both are training collapses, not a hook or measurement artefact.

## 5. Blocking issues
None verified.

## 6. Non-blocking issues and suggested wording fixes
1. **"did not shrink" (short answer and section 3).** On digits10 the coefficient is -0.28, and its seed bootstrap
   [-0.357, -0.175] excludes 0. That is a weak shrink, mostly from the decay sweep. Suggested: "did not shrink
   consistently: weakly negative on digits10 (-0.28, mostly through weight decay), near zero on planted (+0.06),
   positive on global (+0.61). No task came near the pre-registered -0.5."
2. **Fragility of the verdict word.** Add one sentence: planted's +0.06 flips to -0.003 if the recipe is entered once
   per sweep, which would read "unclear". The robust statement is "not supported".
3. **Seed bootstrap provenance.** The RESULT says the bootstrap was "written into the analysis script before the
   results were seen". `e7a_analyze.py` was created at 10:05:13, after the last run row (10:01:05). The sweep logs
   printed per-net R and Adv during the runs. I cannot verify the claim. Suggested: "added after the runs (secondary,
   not pre-registered)".
4. **Deviation 1 (bias decay) is not harmless for magnitudes.** Add the probe result from section 4.1. HA1 and HA3
   are unchanged. Planted and global Adv under decay shrink to -0.3 to -2.5 points without bias decay (instead of
   -2.3 to -7.1). Soften the planted/global numbers in section 4.1 and in the summary to "slightly negative to
   clearly negative, depending on whether biases are decayed".
5. **digits10 output-layer share.** Add one sentence: keeping the 10 x 64 output layer in full in both arms lowers
   digits10 Adv from +23.5 to +17.7 (recipe) and from +22.9 to +16.0 (8 x steps). The marks are unchanged.
6. **"Collapsed" is defined on test accuracy.** Define it on val (or train) accuracy; the set is identical (47 nets).
7. **Global 8 x steps wording.** "blew up to chance with finite but huge weights (R up to 1.3e7)". R is 8 to 53 in 6
   of the 10 seeds, and the training loss is 0.692-0.696 (about ln 2) in every seed, so the output is constant.
   Better: "collapsed to a constant output (training loss about ln 2); R ranged from 8 to 1.3e7". The builder's
   summary also groups the wd 3e-2 global nets with "huge weights". Their weights are numerically 0 (|W|/|W_0| at most
   1e-43 in every layer): decay erased them.
8. **Summary paragraph.** "digits10 at width <= 128 and wd <= 1e-3 (Adv +1.2 to +38.8)" also covers lr 0.3, where all
   nets are at chance and Adv is 0. Add "excluding the chance-level lr 0.3 nets".
9. **Section 4.2.** "With greedy allocation it does not, except at rho 0.05 on digits10." But digits10 at rho 0.2 is
   -0.456 and planted at rho 0.05 is -0.346: negative, though above -0.5. Better: "does not reach -0.5, except ...".
10. **Greedy ranks in one blown-up net.** Global lr 0.3 seed 0 has R = 1.3e24. Its whitened singular values span more
    than 1e17, beyond double precision. My allocator picked different ranks there in 7 rows, but the accuracy is
    identical (chance). The builder's code reproduces its own rows exactly. No effect on anything.
11. **Rank averages include the output layer.** For planted and global it is 1 x 64, so its relative rank is always
    1. This adds a constant 1/6 to every planted and global average in sections 4.1 and 4.3. Within-task comparisons
    and Spearman values are unaffected; cross-task levels are not comparable. Add a note.
12. **Figure (cosmetic).** On the digits10 panel the recipe star is hidden under the steps markers. On the global
    panel the w256, w128 and wd0.03 labels overlap.

## 7. Files
- Scripts: `recompute.py`, `rerun.py` (modes mine, builder, wd0check, tune, wdweights), `compare.py`, `diag_head.py`,
  `probe_wd001.py`, `probe_summary.py`, `ha1_variants.py`, `headroom_check.py`.
- Records (`results/`): `rerun_builder.jsonl` (1799 rows), `rerun_mine.jsonl` (1955), `diag_outfull_digits10.jsonl`
  (200), `wd0check.jsonl` (9), `rerun_tune.jsonl` (18), `probe_wdweights.jsonl` (1380), `probe_wdweights_001.jsonl`
  (690). Rows carry the sha256 prefix of `rerun.py`. `diag_head.py` and `probe_wd001.py` write through
  `rerun.Writer`, so their rows carry `rerun.py`'s identity, not their own.
- Logs (`logs/`): `recompute.log`, `compare.log`, `e7a_analyze_rerun.log`, `rerun_mine.log`, `rerun_builder.log`,
  `wd0check.log`, `tune.log`, `diag_head.log`, `probe_wdweights.log`, `probe_wd001.log`, `probe_summary.log`,
  `ha1_variants.log`, `headroom_check.log`.
