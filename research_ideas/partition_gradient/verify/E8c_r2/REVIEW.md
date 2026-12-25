# Review of RESULT_E8c.md, round 2 (after the round-1 repair)

Reviewer, 2026-12-24. CPU only, 1 thread, `nice -n 15`, `~/.venvs/orin/bin/python` (torch 2.14.1). I read
SPEC_E8c.md, SPEC_E8.md section 0, RESULT_E8a.md (HE3), the round-1 review, the repaired RESULT and its pre-repair
copy (`logs/RESULT_E8c_before_r1.md`), all `code/e8c_*.py`, the code they build on, the logs and all
`results/e8c_*.jsonl`. I wrote only in this folder. I edited no builder file.

## Verdict in one paragraph
The repair fixed round 1's blocking issue correctly. Every pre-registered mark recomputes as stated. Every record
reruns bit for bit with the builder's code, and my own independent code reproduces all 18,720 metric values to
fp64 round-off. I found one new blocking issue. On planted at decay 3e-2 the trained net's metric is nearly rank 1.
So the norm-matched null that the repair added (section 4.3b) is not informative in that cell. The short answer,
4.3b, the summary table and the closing paragraph present it as support for the planted finding. No pre-registered
verdict changes.

## Scripts and records (this folder)
| file | what it does | log |
|---|---|---|
| `recompute.py` | recomputes the RESULT's numbers from the JSONL with my own code. It parses the RESULT's tables and compares them token by token, and it lists the numbers in running text by hand | `logs/recompute.log` |
| `rerun_builder.py` | reruns the builder's own `e8c_run.net_rows` (all 120 nets), `e8c_nulls.one_net` (28 nets) and the curve (3 nets), then compares every field | `logs/rerun_builder_*.log` |
| `rerun_indep.py` | independent reimplementation for all 120 nets, with checks and confound probes P1-P5. It uses my own SGD update, moments from `retain_grad`, hand-written float64 backprop, a trace form with a different association, the square-root form and my own E8a formula | `logs/rerun_indep_*.log` |
| `probes_analyze.py` | summarises the checks and probes P1-P5 | `logs/probes.log` |
| `probe_conc.py` | spectra of S_g', S_h' and of the exact empirical Fisher; c split into heavy and other directions (decay 3e-2) | `logs/probe_conc.log` |
| `matched_ratio.py` | the norm-matched null layer by layer, from the builder's null records | `logs/matched_ratio.log` |
| `kfac_vs_ef.py` | c_EF against c_KFAC(final, delta 0) layer by layer, from the builder's records | `logs/kfac_vs_ef.log` |
| `probe_perm.py` | W_0 with permuted or sign-flipped rows or columns (the round-1 probe, redone) | `logs/probe_perm.log` |
| `logs/builder_r1_analyze_rerun.log` | the builder's `e8c_r1_analyze.py`, rerun | identical to `logs/e8c_r1_analyze.log` |

Records: `rerun_builder_nets.jsonl`, `rerun_builder_nulls.jsonl`, `rerun_builder_curve.jsonl`, `rerun_indep.jsonl`,
`probe_conc.jsonl`, `smoke/` (a 2-net smoke test). All runs exited 0 with 0 errors.
`superseded/rerun_indep_v0.jsonl` holds my first independent run. My probe code divided by an underflowed product
in 10 collapsed global wd0.03 nets, so those nets have error rows. I fixed the division and reran all 120 nets. No
builder number was involved.

## What I reproduced (counts)
- **Numbers in the RESULT, from the JSONL:** 965 checked. 962 are equal after rounding. 2 are off at rounding level,
  and 1 has an ambiguous referent (see Mismatches). Every mark matches: HE12, HE13 (16 cells), HE14, the descriptive
  table (44 values with marks), 4.1-4.6, the raw null table (11 rows) and the new 4.3b table (6 rows). The built-in
  checks, costs, collapsed nets and the 772 undefined rows also match.
- **Code identities**, recomputed now: run 5cc76c9b6e15c834, nulls 54952bd46117b134, analysis 3f32a425c5f29625,
  repair analysis 4fe46d8e8369dc94. All are as stated.
- **The builder's repair analysis** reruns to an identical log in 5.1 s. The only difference is the shell-appended
  `EXIT 0` line. Its part A equals `logs/e8c_analyze.log` line for line, apart from the figure line.
- **Builder's code, rerun from scratch:**
  - all 120 nets: 18,840/18,840 net and metric rows bit-equal (522,892 fields, timing fields excluded);
  - null family, 28 nets (2 seeds per cell, 4 in the primary cells): 1,372/1,372 rows bit-equal;
  - curve, 3 nets: 396/396 rows bit-equal.
- **My independent reimplementation, all 120 nets:**
  - Net rows (test, val, train accuracy, a_T from my own recurrence) are bit-equal in 120/120.
  - c_plain and E8a's formula are bit-equal in 1,440/1,440 values each. E8a's recorded c_l is equal in 720/720
    layers.
  - All other metric values (K-FAC at every delta and window, c_EF, c_TF, c_TFx) differ by at most 2.8e-12 relative.
    The square-root form agrees with the trace form to the same level. Defined or undefined status agrees in every
    row.
  - Per-example gradients (layer 2, 3 examples per net): d_i h_i^T equals autograd of a float64 single-example loss
    to 2.6e-13.
  - Central finite differences: 910 values in 105 nets. The median of each net's worst relative error is 3.7e-9.
    The 12 nets above 1e-6 are all digits10: 10 at decay 0 and 2 at 1e-3 (at most 3.1e-6). There an example's loss
    can be about 1e-9. In the worst net the error falls from 7.9e-3 to 4e-5 when eps grows from 1e-6 to 1e-4
    (`logs/fd_resolution_check.log`), so it is float64 resolution.
  - c_TF draws: the share of drawn labels equal to the true label matches the mean p(true label) within 0.0045 in
    105/105 nets. On digits10 at decay 0 every draw is the true label.
- **Tuning-stage rows:** E8c has none, and no choice is made in E8c. The recipe (lr, steps) was picked in E6 on val
  (`e6_lead_a` tune rows, which store no test). Test is only recorded here. It is used only in an alternative
  collapse reading, which gives the same marks.

## Round-1 issues: was each one fixed correctly?
- **B1 (4.5 sentence):** fixed correctly. The records give c_TF equal to c_EF in 0/10 nets (0/7 planted 3e-2, 0/8
  global 1e-2) outside digits10 decay 0. At tolerance 1e-12 all 12 values differ in every such net. The medians of
  |c_TF - c_EF| are 0.012-0.130.
- **N1:** fixed (0.069; 24.05). **N2:** fixed; the 4.6 numbers are right. **N4, N6, N7:** done as stated. I
  confirmed N7: with float64 logits the BCE loss value is float32, but its gradient is float64 and exact.
- **N5:** done. My own rerun of the cited centring probe gives 1.098 (digits10) and 1.192 (planted), the same as the
  cited 1.10 and 1.19.
- **N3 (norm-matched null, new section 4.3b):** all its numbers reproduce. But its reading on planted is wrong (B1
  below).

## Mismatches
- Beyond rounding: none whose referent is clear.
- Ambiguous referent, 4.3: "The null mean over 40 draws is still -5.5 there" follows a sentence about both c_TF and
  c_EF. It is -5.50 for c_TF and -5.73 for c_EF.
- Rounding level, pre-existing:
  - 0.655 (global 1e-3, c_EF) is printed as 0.65;
  - the null family's 3.73 CPU-minutes is printed as 3.8, the sum of the rounded 2.6 and 1.2.

## BLOCKING issues
- **B1. On planted at decay 3e-2 the metric is nearly rank 1. So the norm-matched null (4.3b) is not informative
  there, and the RESULT uses it as support for the planted finding.** The numbers come from `probe_conc.log`,
  `probes.log`, `matched_ratio.log` and `kfac_vs_ef.log`.
  - **Facts.**
    - In the median layer, S_g' and S_h' each put 99% of their trace in one eigenvalue (effective rank 1.02).
      99.0% is the cap that the 1% damping allows.
    - The exact empirical Fisher (4096 x 4096; seeds 0 and 1, layers 2 and 3) has effective rank 1.0. Its top
      eigenvector carries 100.0% of c_EF's denominator for W_0.
    - In K-FAC, the heaviest eigen-pair carries 86% of den(W_0). c on the other 4,095 pairs is 0.34 (d +0.33
      against the null, UNCLEAR). Beyond the top 16 pairs it is 0.00.
    - So per layer, c(W_0) is about W's coordinate along one direction divided by W_0's.
  - **Consequence for 4.3b.** In such a metric a null rescaled to W_0's metric norm is about ±c(W_0) in every layer.
    Measured ratio c_matched(k) / c(W_0) per layer: median |ratio| 0.92 (K-FAC), 1.00 (c_EF, c_TF). 25% (K-FAC) to
    35% (c_EF) of the matched draws exceed 0.9 c(W_0), and some exceed c(W_0) (largest ratio 1.19-1.43). "0/280
    reach c(W_0)" holds only for the 4-layer mean, where the random signs partly cancel. The smallest margins are
    0.07 / 0.04 / 0.01.
  - **What the REAL marks then test.** With a symmetric ±c(W_0) null, the 40/40 REAL marks test little more than
    c(W_0) > 0. The numbers show this. Against the mean matched null planted gives +1.233 [+1.034, +1.412]. Against 0
    it gives +1.213 [+1.059, +1.381]. That is the weakness the RESULT already states for the averaged raw null (N4).
  - **Where the null is informative.** On digits10 at 3e-2 it is: no matched null exceeds 0.74 c(W_0) in any layer
    (median |ratio| 0.13-0.16). It is weak on planted 1e-2 and global 1e-2 (median |ratio| 0.39-0.66, maxima above 1).
  - **Closing check (4) is uninformative here too.** On planted 3e-2, c_EF equals c_KFAC(final, delta 0) per layer
    to a median 0.7% for W_0, and to 2% even for the unrelated init. In the other cells the null differs by 33-506%
    between the two metrics. So on planted 3e-2 HE14 repeats HE12 rather than testing the Kronecker factorisation.
    It is informative on digits10 (null 125%, W_0 11%).
  - **Affected text:** the short-answer bullet "Exploratory, post hoc, added in the repair"; section 4.3b; the summary
    table row "Exploratory (repair)"; section 9 row N3 ("firmer on planted": yes); the closing sentence "Against a
    null rescaled ... REAL in 40/40 draws"; closing check (4).
  - **What still supports the planted finding** (both unaffected):
    - c(W_0) is stable across nets (between-net sd 0.24). For a ratio of single coordinates the null would be
      Cauchy-like, and no raw null draw is as tight (0/40).
    - W_0 has a far larger metric norm than an unrelated init (4.4).
  - **Suggested text** (short answer and closing): "A null rescaled to W_0's metric norm (exploratory, post hoc) is
    informative on digits10, where it gives REAL in 40/40 draws and, at decay 3e-2, stays below 0.74 c(W_0) in every
    layer (0.79 at most at any decay). It is not
    informative on planted at decay 3e-2. There the trained net's metric is nearly rank 1: S_g, S_h and the exact
    Fisher each put about 99% or more in one direction. So a rescaled null is about ±c(W_0) in each layer, and its
    REAL marks test little more than c(W_0) > 0. On planted at 3e-2, c(W_0) is W's coordinate along one direction per
    layer divided by W_0's. The K-FAC and exact Fisher metrics coincide there, so HE14 repeats HE12. The planted
    finding rests on the pre-registered marks, the stability of c(W_0) across nets and W_0's large metric norm."
  - **No pre-registered verdict and no recorded number changes.**

## Implementation against the SPEC (checked; no defect found)
- **Trace form = E8a's c_l at E8a's damping.**
  - fp32-equal in 630/630 non-collapsed layers.
  - My own E8a-formula code gives E8a's recorded c_l bit for bit in 720/720 layers.
  - In collapsed nets every damped eigenvalue is below sqrt_pair's 1e-12 floor, as section 2 says.
- **Damping** is S + delta x mean(diag S) x I, applied to both S_h and S_g. My independent version agrees at every
  delta.
- **Final window and per-example gradients:** the moments are over the whole training set at the final weights,
  with true labels, in float64. They were checked by autograd and finite differences (above).
- **c_EF, c_TF, c_TFx** follow the SPEC. The draws use generator 120000 + s, 8 draws, softmax or sigmoid
  probabilities.
- **Null W_0'** is layer l of `common.MLP(..., seed=50000 + s)`, so the same He-uniform distribution as W_0. It is
  independent of the net. The family has 400 distinct seeds per (task, decay), none equal to a training seed.
- **Marks** are REAL / ARTIFACT / UNCLEAR as pre-registered, on per-net means over hidden layers 1-4, with one list of
  per-seed differences into `common.paired_ci`. HE13 "holds" means all six delta > 0 cells are REAL. The verdict
  words follow the marks.
- **Collapsed nets:** train accuracy < 1/K + 0.05. That gives 15 nets: planted wd0.03 seeds 2, 6, 9; global wd0.01
  seeds 0, 8; global wd0.03 all. The marks are the same with all nets and with E8a's test rule.

## Confound probes (exploratory, mine; decay 3e-2, HE12 metric, non-collapsed nets)
| probe | digits10 | planted |
|---|---|---|
| c_KFAC(W_0), HE12 | 1.049 | 1.213 |
| S_h centred / S_h and S_g centred | 1.098 / 1.099 (REAL) | 1.192 / 1.192 (REAL) |
| bias included in the metric ([h; 1], [W b]) | 1.049 (REAL) | 1.157 (REAL) |
| c_EF after dropping the top 1% / 10% of examples | 1.071 / 1.323 (REAL) | 1.210 / 1.249 (REAL) |
| effective number of examples in den_EF(W_0) | 138 | 1343 |
| metric cosine cos_M(W, W_0) / cos_M(W, W_0') | 0.913 / 0.013 | 0.946 / -0.319 |
| W_0 permuted or sign-flipped (5 variants; mean over nets) | -0.11 to +0.20 | -2.5 to +2.6 (noisy) |
| share of den(W_0) in the top 16 K-FAC pairs (of 4096) | 0.88 | 1.00 |

- The bias, the mean-activation direction and a few dominant examples do not produce the effect.
- Permuted or sign-flipped W_0 gives about 0 on digits10, so the effect needs W_0's arrangement. My random draw
  gives a different range (-0.11 to +0.20) from the round-1 draw the RESULT cites (-0.15 to +0.13). Both are near 0.
- The effect lives in a few metric directions. See B1 for planted and N1 for digits10.

## Non-blocking issues and suggested wording fixes
- **N1. Scope of "about one W_0" on digits10.**
  - At decay 3e-2, 16 of 4,096 K-FAC eigen-pairs carry 88% of den(W_0), and 64 carry 99.5%.
  - The exact empirical Fisher has effective rank about 7; its top 16 eigenvectors carry 99.5% of den_EF(W_0).
  - c(W_0) on the pairs beyond the top 16 is still 1.03 (REAL against the null). Beyond the top 64 it is -0.01.
  - Suggested: "On digits10 at decay 3e-2, c(W_0) of about 1 holds in the 16-64 directions that carry the trained
    metric. In the remaining directions W has none of W_0, as c_plain = 0.05 says."
- **N2.** In 4.3, write "-5.5 (c_TF) and -5.7 (c_EF)".
- **N3. Rounding.** Print the global 1e-3 exact-Fisher value as "0.65-0.66". Print the null-family cost as 3.7
  CPU-minutes.
- **N4.** 4.4: "a small |W_0'|_M is why the null projections scatter" is right. Where the metric is nearly rank 1, the
  deeper reason is that den(W_0') is about one squared random coordinate. So c(W_0') is a ratio of two coordinates,
  which has Cauchy-like tails. Optional sentence.
- **N5.** 4.3b caveat: "the raw null is conservative" is loose. The raw null is the exchangeable null. It is
  calibrated but has little power because of its heavy tails. Suggested: "the raw null is valid but weak".
- **N6.** Closing: the permuted-W_0 range (-0.15 to +0.13) comes from one random draw. My draw gives -0.11 to +0.20.
  Suggested: "about 0 (-0.2 to +0.2)".
