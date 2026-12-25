# Review of RESULT_T4ab.md, round 1

Reviewer: independent agent, 2026-12-24. Scope: SPEC_T4 sections T4a and T4b, the builder's scripts
`code/t4ab_*.py`, its records `results/t4ab_*.jsonl`, `results/t4ab_zs_cells.csv`, `figures/t4ab_zs_drop.csv`, and
`RESULT_T4ab.md`. CPU only, at most 2 of my processes at a time. Everything I wrote is in this folder.

## Verdict
- **No blocking issues.** Every verdict and every prediction outcome in the RESULT is reproduced.
- Every table number in the RESULT is reproduced exactly from the JSONL. Two text numbers are wrong (minor). A few
  sentences need sharper wording. One interpretation (HT12) needs a stated caveat.

## 1. What I reproduced

### 1.1 Recompute from the records (`recompute.py`, `logs/recompute.log`)
- My own script, independent of `t4ab_analyze.py` (it shares only `common.paired_ci`, as the SPEC asks).
- It rebuilds every table row of the RESULT in the RESULT's format and looks for it verbatim in the file.
- 128 table rows plus the 96 appendix rows: **2,139 numbers, 0 rows not found**.
- This covers HT9 (picks, val gains, tie counts, base and picked test, d, marks), HT10, HT11, HT12, HT13 and the
  fresh-seed HT13 columns, tables 4.1, 4.3, 4.4, 4.5, 4.7, and both cost tables.
- Table 4.6 does not match verbatim only because the RESULT shortens the cells (for example it drops the
  `[min, max]` of |G1|_F). Every number in it matches my values.
- `results/t4ab_zs_cells.csv`: 6,912 of 6,912 numbers equal mine. `figures/t4ab_zs_drop.csv`: 384 of 384 equal mine
  (`check_csv.py`, `logs/check_csv.log`).
- About 190 numbers in the text also match (summary, sections 2, 3.x bullets, 4.x bullets, 6, deviations). The
  exceptions are listed in section 2 below.
- Built-in checks recomputed against the source records, not against the builder's flags:
  - bases vs `t1_base.jsonl`: 80 of 80 final (val and test) and 24 of 24 tuning (val);
  - eta = 1 vs `t1_zs.jsonl`: 3,840 of 3,840 (val and test);
  - T4b rebuilt rows vs `t1_final.jsonl` / `t2_final_mlp64_s*.jsonl`: 80 of 80 and 40 of 40;
  - fresh rows vs `t2_fresh_mlp64_s*.jsonl`: 20 of 20.
- Test was never read on tuning seeds: 0 tuning-seed cells have a test value.
- Code identities in every row equal the current files (`t4ab_zs` a287ce12d18c142b, `t4ab_cut` 7f925a43ac26d95b,
  `t4ab_cos` fc0320f1cbd704f8, `t4ab_fresh` da3a0eaa34ac2bc5, `t4ab_curve` 101f254b0bac5d30). The frozen files have
  the stated hashes.

### 1.2 T4a rerun with my own implementation (`rerun_zs.py`, `compare_zs.py`, `logs/compare_zs.log`)
- I wrote the loops from SPEC_T4 directly, without `t4ab_zs.py` or `tcommon.Looped`. Layers are applied with
  `F.linear` from the cached T1 weights.
  - damped: (1 - eta) z_t + eta B(c(u, z_t)), and z_T goes to layer j + 1;
  - avg: z_1 + ... + z_T summed in order, then divided by T;
  - noise: z_1 + |z_T - z_1| xi / |xi| per example, with the generator seeded 110000 + seed.
- I reran all 104 (arch, task, seed) items, both tuning and final seeds.
- **All 29,952 cells match exactly** (val on every cell; test on the 23,040 final-seed cells), for every method.
  All 104 base rows match too.
- The |z_t| fields are bit-equal: znorm 19,968 of 19,968, zbar_norm, znoise_norm and move_norm 4,992 of 4,992 each.
- So the damped and averaged formulas are right, z_T or zbar goes on to layer j + 1, and the noise vector and its
  per-example norm are right.
- eta = 1 reproduces T1 exactly. Damped eta < 1, avg and noise match an independent implementation bit for bit.

### 1.3 T4b rebuilds (`rerun_cut.py`, `compare_cut.py`, `logs/compare_cut.log`)
- I retrained all 120 nets from scratch (T1 `ft-loop` and `lo-loop`, T2 `sc-loop`, 4 tasks, seeds 0-9). I used the
  T1 and T2 training libraries directly, not `t4ab_cut.py`.
  - 120 of 120 equal their recorded T1 / T2 rows exactly.
  - 120 of 120 have state dicts bit-equal to the builder's saved weights.
- I probed them with my own forward, not `Looped.forward`:
  - 510 of 510 probe test accuracies and 510 of 510 val accuracies equal the builder's;
  - 960 of 960 accuracies at T = 1..8 equal `t4ab_curve.jsonl`;
  - fp ratio, fb ratio, path norms, |z_t| and per-pass change are bit-equal (largest relative difference 0);
  - T = 1 is bit-equal to the plain base forward in 120 of 120.
- Fresh seeds 10-19 (40 nets): 40 of 40 equal the builder's rows. This includes the 20 new digits2 / digits10 runs,
  so those are reproducible.
  - 39 of 40 have bit-equal weights. The 40th is planted seed 16. It diverges at step 17 in both runs, and its weights
    are all NaN, which `torch.equal` never calls equal.
  - 170 of 170 test accuracies and 320 of 320 curve accuracies match.
- Tuning-stage rows: 15 of 15 equal their recorded val (and train for T2):
  - T1 `s2` at the picked recipe: ft-loop digits2, ft-loop digits10, lo-loop planted, seeds 100-102;
  - T2 `stage2` loop: digits10 and global, seeds 100-102.

### 1.4 Spec checks (all pass)
- **eta = 1 vs T1.** It is checked exactly, val and test, on all 3,840 final-seed cells. `0 * z + bz = bz` exactly for
  finite z, and no cell is non-finite.
- **Matched noise.** The per-example norm is |z_T - z_1| from the plain loop, with xi ~ N(0, I), 64 numbers per
  example. The generator is seeded 110000 + seed once per (arch, task, seed) and reused for every cell, val drawn
  before test. This is equivalent to the RESULT's "re-seeded for every cell".
- **HT9 selection.** It uses only the tuning seeds' val counts (exact fractions). The candidates are 240 damped and
  avg cells; noise is excluded and eta = 1 is included, as the SPEC says. Ties go to smaller T, then larger eta (avg
  after 0.1), then T1's (variant, pair) order.
  - My own pick code gives the same 8 picks and the same tie counts.
  - Only res64 digits2 reaches the eta rule. The alternative "avg first" gives rep (2,3) T=2 avg, -0.19
    [-0.53, +0.11], which is still FAILS.
  - Reading "earlier pair" without the variant gives the same picks.
- **HT10 / HT11 counting.** The counts are pooled per arch over 4 tasks x 48 cells. HURTS is defined on the drop
  (base - cell) and the per-cell marks come from `paired_ci` on one list of 10 per-seed differences.
- **What T = 1 means.** `Looped.forward` applies the feedback only for t >= 2. So T = 1 is the wrapped base's plain
  forward for every variant, and the path is never used. For `ft-loop` this is the fine-tuned base, for `lo-loop` the
  original base, and for `sc-loop` the base trained inside the loop. I confirmed it with my own forward.
- **Path size and fb ratio.** These match the SPEC: alpha; |F|_F; |G1|_F and |G2|_F; and mean |c(u, z_{t-1}) - u| /
  |u| on test, which for `rep` is |z - u| / |u|.
- **Divergent or near-chance nets.**
  - No T4b net diverged. The lowest test accuracy at T_train is 0.87 (planted), 0.88 (global), 0.96 (digits2) and 0.95
    (digits10).
  - HT13's fresh planted includes the diverged seed 16 at d = 0. Without it the result is +26.71 [+23.21, +29.46]
    9/9, still WORKS.
  - T = 1 accuracies of 0.25 / 0.27 really are below chance. The global and digits2 test labels are 0.48-0.50
    positive.
- **Verdict words.** They follow the pre-registered marks in every row.

## 2. Mismatches (numbers and text)
No table number differs. In the text:
1. **Deviation 2** says the 7 exact ties on res64 digits2 are "7 tied cells at T = 2". They are 5 at T = 2 (add (2,3)
   eta = 1; rep and add (2,3) eta = 0.5; rep and add (2,3) avg) and 2 at T = 3 (rep and add (2,3) eta = 0.25). The pick
   is unchanged.
2. **Section 1** says `results/t4ab_nets/` is 11 MB. The 160 files total 14.9 MB (`du`: 14 MB). 11 MB fits the first
   120 nets, before the 40 fresh nets were added.
3. **Section 4.1** says avg hurts "about as much [as eta = 0.5] on res64" for T > 2. In fact avg hurts more on res64 in
   20 of 24 (task, variant, T > 2) rows (unrounded means from `figures/t4ab_zs_drop.csv`). The gap reaches 14.7 points
   (digits10 `add` T = 8: 58.6 vs 43.9) and 10.0 points (digits10 `rep` T = 8: 68.3 vs 58.3). The 4 exceptions are
   `rep` planted and global at T = 3 and 4, where avg is 0.07-0.20 points better.
4. **Section 4.5 and the summary JSON** say "No (probed) net gains from more passes than it was trained with". This
   holds for every group mean. Per net, 28 of 160 nets score higher at some T > T_train, by at most 0.56 points (2 of
   360 test answers; T2 digits10 seed 5 at T = 3, for example). Say "no group mean rose".
5. **Section 4.5** says the T2 digits10 `lin` loop falls "sharply at T_train + 1". The drop there is 2.28 points; the
   sharp drop comes at T_train + 3 (24.50 points).
6. **Section 4.1 / analysis log header.** "|z_T - z_1| / |z_1| (mean over examples ...)" is computed as mean |move| /
   mean |z_1| per (seed, pair), then averaged. That is a ratio of means, not a mean of per-example ratios.

## 3. BLOCKING issues
None. I found nothing that changes a verdict, a reported table number, or a primary conclusion.

## 4. Non-blocking issues (verified; suggested fixes)

### 4.1 HT12 "switched itself off" is really "never switched on" (important wording)
The marks are right. But the reading "the loop switched itself off" is not supported, because on digits fine-tuning
has almost no training signal. Measured on the 10 rebuilt T1 `ft-loop` nets per task (`logs/compare_cut.log`):

| task | pick | base train acc before | loss at step 0 | grad norm, path | grad norm, base | base weights moved |
|---|---|---|---|---|---|---|
| planted | rep | 0.9335 | 1.8 | - | 5.56 | 6.2% |
| global | rep | 0.9523 | 1.49 | - | 5.97 | 6.2% |
| digits2 | mlp (4,5) | 1.0000 | 1.9e-05 | 4.0e-04 | 2.0e-04 | 0.06% |
| digits10 | add (3,4) | 1.0000 | 1.9e-05 | 2.9e-05 | 1.3e-04 | 0.13% |

- The digits bases already fit the training set (100%, loss 1.9e-05). The zero-initialised paths therefore get
  gradients of about 1e-4, and the base weights barely move either.
- The path stays at zero because nothing is learned, not because training turned the loop off.
- Suggested text for 3.4: "On digits the base already fits the training set (train accuracy 1.0, loss 2e-05), so
  fine-tuning moves neither the base (0.06-0.13% of its weights) nor the zero-initialised path. HT12's prediction held,
  but this does not show that a loop learns to switch itself off; it never moved off its zero start."
- The T1 `lo-loop` digits paths stay at zero for the same reason.

### 4.2 HT9 prediction on res64: state both readings
- The SPEC's words say "at most a small gain (UNCLEAR, or a WORKS below +1 point)". The builder reads the mark list
  literally, so the FAILS marks mean "not held". That is defensible and conservative.
- Under the plain words "at most a small gain", FAILS (no gain) is consistent with the prediction.
- Suggest: "not held under the listed marks; the plain-words reading would count it as held".

### 4.3 HT11 on res64 rests on `add` and the digits tasks
- The pooled count is 156/192 = 81.2%. Per task it is planted 36/48 (75%), global 24/48 (exactly 50%, so not "more
  than half"), digits2 48/48 and digits10 48/48.
- `rep` cells on planted plus global give 12/48. Suggest one sentence giving the per-task reading.
- On my fresh seeds (section 5) it is planted 28/48, global 25/48, and pooled 146/190 = 76.8%.

### 4.4 Section 4.4: on res64 the move is non-negative by construction
- In `ResMLP`, h_1 = relu(.) >= 0 and every block adds a ReLU branch. So z_1 >= 0, and each pass adds a non-negative
  vector: z_{t+1} >= z_t elementwise for `rep` and `add`.
- I checked this: min(z_8 - z_1) = 0 on all res64 tasks, while on mlp64 it is -29 to -116 (`res64_sign.py`,
  `logs/res64_sign.log`). Hence cos_move >= 0 and |z_t| is non-decreasing on res64, whatever the weights.
- A non-negative move with shuffled coordinates already has cos +0.13 to +0.32 with z_1.
- The measured +0.27 to +0.94 is above that baseline in most groups, but "the loop mostly lengthens z_1" is partly
  structural. Mention this in the hypothesis of 4.4 and next to the res64 growth in 4.3.

### 4.5 Fresh seeds for the positive T4a counts
- SPEC.md says a WORKS on the standard tasks is checked on seeds 10-19. HT10 ("holds", built from WORKS marks) and HT11
  on res64 had no fresh-seed check. T1 has no bases for seeds 10-19.
- I ran the check (section 5). Everything holds, so the RESULT can cite it.

### 4.6 Deviation 1 cannot be verified from the files
- `t4ab_analyze.py` was last modified at 16:41, after all runs (16:26-16:37), and no earlier version is kept. So the
  records cannot show that the operationalisations were fixed before the full runs.
- The operationalisations do follow the SPEC's wording. The alternatives I tried change no verdict:
  - HT9 avg-first tie rule: FAILS;
  - HT10 CI-lower-only: 179/180 and 167/168;
  - HT10 "smaller mean drop": 180/180 and 168/168.
- One reading that is not the SPEC's would fail: "eta = 0.25 no longer HURTS" gives 43/180 and 35/168. The RESULT
  already reports that eta = 0.25 still HURTS in 137 and 133 cells.

### 4.7 Minor
- Deviation 5 wording: xi is "drawn once per (arch, task, seed) and reused for every cell", which is equivalent to
  re-seeding per cell.

## 5. Extra runs that tried to break the claims
- **Fresh seeds 10-19 for T4a** (`fresh_bases.py`, `rerun_zs.py --seeds 10-19 --nets nets`, `fresh_analyze.py`,
  `logs/fresh_analyze.log`).
  - My base trainer (T1's code path) first reproduced 16 of 16 final-seed T1 bases bit for bit (seeds 0 and 1, every
    arch and task). It then trained 80 new bases at T1's recipes; none diverged.
  - HT9, with the tuning-seed picks unchanged: **FAILS on all 8** (d from -0.28 to -0.08; CI below 0 on mlp64 global,
    res64 planted and res64 global).
  - HT10: **holds** on mlp64 (168/177 = 94.9%) and on res64 (164/165 = 99.4%).
  - HT11: **holds** on res64 (146/190 = 76.8%). On mlp64 it is 0/177, and noise hurts less in 169.
  - No damped or avg cell gains over the base (0 of 1,920). The largest mean gain is +0.19.
  - All T4a conclusions survive fresh seeds.
- **HT12 training signal** (table in 4.1 above).
- **Sign structure of the res64 move** (4.4 above).
- **HT13 without the diverged fresh net**: still WORKS (1.3 above).

## 6. Files (this folder)
- Scripts: `recompute.py`, `rerun_zs.py`, `compare_zs.py`, `rerun_cut.py`, `compare_cut.py`, `check_csv.py`,
  `fresh_bases.py`, `fresh_analyze.py`, `res64_sign.py`. All use the repository entry-point template.
- Records:
  - `rerun_zs.jsonl` (30,056 rows), `rerun_cut_w0.jsonl` / `_w1.jsonl` (120), `rerun_fresh.jsonl` (40) and
    `rerun_tune.jsonl` (15);
  - `fresh_bases_w0.jsonl` / `_w1.jsonl` (16 checks and 80 fresh bases) and `fresh_zs.jsonl` (23,120 rows, seeds 10-19);
  - fresh base weights in `nets/` (6.5 MB, git-ignored by `*.pt`).
- Logs: `logs/*.log`. Every run log ends with an `EXIT ... 0` line and `exit_code=0`, or with `EXIT ... 0` for the
  foreground analysis scripts.
