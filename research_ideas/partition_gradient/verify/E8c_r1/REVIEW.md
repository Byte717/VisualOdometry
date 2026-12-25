# Review of RESULT_E8c.md, round 1

Reviewer, 2026-12-24. CPU only, 1 thread, `nice -n 15`, `~/.venvs/orin/bin/python`. I read SPEC_E8c.md, SPEC_E8.md
section 0 and E8a, RESULT_E8a.md (HE3 and its review sections), RESULT_E8c.md, the builder's scripts
(`code/e8c_run.py`, `code/e8c_nulls.py`, `code/e8c_analyze.py`), the code they build on, their logs and all
`results/e8c_*.jsonl`. I wrote only in this folder. I edited no builder file.

## Verdict in one paragraph
The RESULT is right, with one wrong sentence. Every pre-registered mark recomputes as stated. The implementation
matches the SPEC: my own independent rerun of 49 nets reproduces the builder's records to fp64 round-off, and
E8a's c_l bit for bit. I tried to break the main claim with confound probes. They did not break it. Removing the
mean-activation direction leaves c(W_0) near 1, and permuted copies of W_0 give about 0. One sentence in section
4.5 states the opposite of the records (blocking, a one-line fix). On planted, a sharper null than the
pre-registered one makes the result firmer than the RESULT says. This is non-blocking.

## Scripts and records (this folder)
| file | what it does | log |
|---|---|---|
| `recompute.py` | recomputes every number of the RESULT from the builder's JSONL with my own code; `common.paired_ci`; own mark rule | `logs/recompute.log` |
| `rerun.py` | independent reimplementation. Own SGD loop: traj30 moments come from `retain_grad`, not from module hooks. Own float64 per-example gradients: autograd of the summed per-example torch losses. Own c_plain, c_KFAC, c_EF, c_TF, c_TFx. Gradient checks and confound probes | `logs/rerun_*.log` |
| `compare.py` | compares my rerun rows with the builder's rows | `logs/compare_all.log` |
| `probes_analyze.py` | summarises the confound probes | `logs/probes_all.log` |
| `matched_null.py` | exploratory: null rescaled to W_0's metric norm, built from the builder's null family | `logs/matched_null.log` |
| `logs/builder_analyze_rerun.log` | the builder's `e8c_analyze.py` rerun (no `--fig`) | identical to `logs/e8c_analyze.log` |

Records: `rerun_main.jsonl` (36 nets, all 12 cells), `rerun_primary.jsonl` (13 more nets, so that both primary
cells are complete), `rerun_curve.jsonl`, `rerun_nulls.jsonl`, `rerun_smoke.jsonl`. `superseded/` holds two
earlier smoke files from a bug in my own finite-difference check. My float32 loss made the difference quotient
useless. No builder number was involved. All my runs exited 0 with 0 errors.

## What I reproduced (counts)
- **Numbers in the RESULT from the JSONL:** 711 checked; 709 equal after rounding; 2 rounding-level misses (N1).
  All checks match. All marks match: HE12, HE13 (16 cells), HE14, the descriptive table (44 values and marks),
  sections 4.1-4.6, the null-family table (11 rows), the costs, collapsed nets and undefined rows (772).
- **The builder's analysis script** reruns to the same output as its log, line for line.
- **Code identities** recomputed now: run 5cc76c9b6e15c834, nulls 54952bd46117b134, analysis 3f32a425c5f29625, as
  stated. `common.py` and `e6c_kfac.py` are unchanged against git HEAD.
- **Independent rerun, 49 nets.** Every (task, decay) cell has 2 to 10 seeds, including 6 collapsed nets and
  planted wd0.03 seed 7.
  - Net rows: val, test, train accuracy, train loss, collapse flag and a_T are bit-equal in 49/49.
  - c_plain and E8a's sqrt_pair path are bit-equal in 1176/1176 values. E8a's recorded c_l is equal in 294/294
    layers.
  - All other metric values (K-FAC at every delta and window, c_EF, c_TF, c_TFx; 6468 values): max relative
    difference 6.6e-13, max absolute 2.8e-13. This is operation order in fp64. Defined or undefined status agrees
    in every row.
  - The c_TF match to 1e-14 implies my label draws equal the builder's. The share of drawn labels equal to the
    true label matches the mean predicted probability of the true label in every net (for example digits10
    wd0.03 seed 6: 0.892-0.915 against 0.910). On digits10 wd0 every drawn label is the true label (3/3 nets).
- **Exploratory curve** (seed 0, rerun with my own snapshots): 264 values, max relative difference 8.4e-14.
- **Null family** (k = 1-3 on 4 nets, computed independently): 96 values, max relative difference 1.7e-14.
- **Per-example gradients** (49 nets, layer 2, 3 examples each):
  - d_i h_i^T against a single-example autograd gradient: max relative difference 1.2e-14.
  - Central finite differences in float64: 124 done, max relative difference 2.3e-6. 23 were skipped where the
    loss change is below float64 resolution.
- **Eigenvalue floor in collapsed nets** (planted wd0.03 seed 2, global wd0.01 seed 0): every eigenvalue of the
  damped S_g and S_h is below 1e-12. So sqrt_pair clamps them all, and E8a's c_l there is the plain projection,
  as section 2 says. A non-collapsed control net (planted wd0.03 seed 3) has its smallest eigenvalue at 3.8e-5.
- **Tuning-stage rows:** E8c has none. Nothing is selected, and only final seeds are used.

## Mismatches
- Beyond rounding: one, the 4.5 sentence (B1).
- Rounding level: two (N1).

## BLOCKING issues
- **B1. Section 4.5 states the opposite of the records.** "At every other (task, decay) the two differ in 0/10
  nets." The records and the builder's own log (lines "c_TF (8 draws) equal to c_EF ...") show c_TF *equal* to c_EF
  in 0 nets: 0/10, 0/7 at planted 3e-2, 0/8 at global 1e-2. So they differ in every net. Fix: "At every other
  (task, decay) they are equal in no net (0/10; 0/7 planted 3e-2; 0/8 global 1e-2)." No verdict or conclusion
  changes.

## Implementation against the SPEC (all checked; no defect found)
- **Trace form = E8a's c_l at E8a's damping.** tr(S_g' W S_h' V^T) / tr(S_g' V S_h' V^T) with S' = S + delta x mean
  diag(S) x I on both factors.
  - Recomputed in my rerun. It equals E8a's sqrt_pair inner product to fp64 round-off wherever the eigenvalue
    floor is inactive. Each damping is applied to both S_h and S_g, as the SPEC says.
- **Final window.** S_h and S_g are means over the whole training set at the final weights, true labels, on a
  float64 copy. Per-example d_i was checked by autograd and finite differences (above).
- **c_EF, c_TF and c_TFx** follow the SPEC formulas.
  - c_TF samples 8 labels per example from softmax or sigmoid with generator 120000 + s.
  - For the binary tasks, bernoulli(sigmoid(logit)) is P(y = 1), which is correct.
- **Null W_0'.** Layer l of `common.MLP(..., seed=50000 + s)`, so the same He-uniform distribution as W_0. It is
  independent of the net's init, data and training.
  - In the null family, seeds 50000 + 1000k + s give 400 distinct inits, none equal to a training seed.
  - The init is symmetric and c(-V) = -c(V), so the null is centred on 0, as the RESULT says.
- **Statistics and marks.** Per net, the mean over hidden layers 1-4; one list of per-seed differences into
  `common.paired_ci`. REAL / ARTIFACT / UNCLEAR as pre-registered. HE13 "holds" = all six delta > 0 cells REAL.
- **Collapsed nets.** Rule: train accuracy < 1/K + 0.05. Collapsed: planted wd0.03 seeds 2, 6, 9; global wd0.01
  seeds 0, 8; global wd0.03 all. Marks are the same with all nets and with E8a's test-based rule.
  - The non-collapsed primary reading was fixed after the per-net values had been printed (deviation 1). Since all
    three readings give the same marks, this is harmless.
- **Test set.** No choice in E8c uses test; test is recorded only. The collapse rule uses train accuracy.
- **Verdict words.** They follow the pre-registered marks: HE12 REAL/REAL, HE13 holds/holds, HE14 c_TF REAL/REAL,
  c_EF REAL/REAL (no prediction), global not marked.

## Confound probes (exploratory, mine, not in the SPEC; `logs/probes_all.log`)
Each value is the mean over hidden layers 1-4 and non-collapsed nets, at decay 3e-2. The two columns are
digits10 (10 nets) and planted (7 nets).

| reference / metric | digits10 | planted |
|---|---|---|
| c_KFAC(W_0), HE12 metric | 1.049 | 1.213 |
| S_h centred (mean activation removed) | 1.098 (d +1.069 [+0.906, +1.237] REAL) | 1.192 (d +3.710 [+2.043, +5.753] REAL) |
| S_h and S_g both centred | 1.099 | 1.192 |
| only the mean direction, S_h = mu mu^T | 0.411 | 1.261 |
| c_EF with centred h | 1.020 | 1.114 |
| share of the metric norm of W_0 carried by mu mu^T (median) | 0.055 | 0.475 |
| W_0 permuted (rows, columns, both) or sign-flipped (rows, columns), HE12 metric | -0.15 to +0.13 | -2.6 to +0.8 (as noisy as the null) |

- **Mean-activation direction.** It does not produce the effect. With the mean removed, c(W_0) stays at 1.10 and
  1.19. On digits10 the mean direction alone gives 0.41.
- **The bias.** The bias is not part of W or of the metric. Decay is isotropic, so W_T = a_T W_0 + R_T exactly
  (E8a). At a_T 6e-18 the value comes entirely from the gradient-built part R_T. It is not a leftover of W_0 in
  some direction that decay does not touch.
- **A few dominant examples.** No: the largest single example's share is small (RESULT 4.5), and the K-FAC
  average gives the same value.
- **Permuted or sign-flipped W_0** has W_0's exact entries but gives about 0 on digits10. So the effect needs
  W_0's arrangement, unit by unit. A generic property of the entry distribution or of the metric does not explain
  it.
- **The trained weights of another net** as a reference: uninformative (few nets, and one partner collapsed). Not
  used.

## Non-blocking issues and suggested wording fixes
- **N1. Rounding.**
  - Descriptive bullet: c_plain - a_T on digits10 at decay 1e-3 is 0.0685. Print 0.069, not 0.068: 0.068 came
    from subtracting the rounded values.
  - Section 4.4: "median 24.1" over all null draws is 24.05. Print 24.0, or 24.05.
- **N2. Section 4.6 wording.** "c_plain falls fast but not like a_t ... So the second prediction holds only
  roughly" contradicts itself. Suggested: "c_plain falls with a_t at first (0.09 at 10%), then stays at 0.05 while
  a_t falls to 6e-18. The second prediction does not hold as stated."
- **N3. Planted: the null is weak for a known reason, and a norm-matched null is firmer** (exploratory,
  `matched_null.py`, built from the builder's 40 nulls per net).
  - c(aV) = c(V)/a. Rescaling each null to W_0's metric norm is the same as comparing metric cosines.
  - Planted 3e-2: the within-net sd falls from 4.4 to 0.45. z is 2.4 (min 1.8), against 0.3 with the raw null.
  - 0 of 280 matched nulls are >= c(W_0), and the HE12 mark is REAL in 40/40 matched draws. c_TF and c_EF behave
    the same way. Every other cell is REAL in 40/40, except global decay 0 in the Fisher metrics.
  - Caveat: a rescaled isotropic null ignores that W_0 lies in high-metric directions. It may be anti-conservative,
    while the raw null is conservative.
  - Suggested: in 4.3, the closing paragraph and the short answer, say that "fragile" and "'well above a null
    reference' does not hold net by net" refer to the raw null. Its spread is set by the null's small metric norm
    (4.4). Against a null of W_0's metric norm, c(W_0) is above all 40 draws in every planted net.
- **N4. "The difference against the averaged null is REAL."** The null is centred on 0, so this mostly tests
  c(W_0) > 0. Suggest saying so. The stability argument (0/40 draws as tight) is the stronger of the two
  statements.
- **N5. Closing paragraph, "it is not an artifact of how it was computed".** The checks the builder ran support
  this: damping, window, the Kronecker factorisation, reproduction, and a few examples. My probes add the
  mean-activation direction and the arrangement of W_0. Suggest naming the checks the claim rests on.
- **N6. Built-in check "trajectory moments equal E8a's".** E8a stored no moments, so the RESULT checks them
  through c_l (720/720 bit-equal). That is a fair proxy. It should be listed in section 7 as a deviation.
- **N7. A note only.** `common.loss_fn` returns a float32 loss for the binary tasks when the logits are float64,
  because of `y.float()`. This matters only for finite-difference checks: it broke my first one. The builder's
  values use hand-written float64 output gradients and are not affected.
