# G03_lines: blind recomputation notes

## Readings fixed before running (written before any value was computed)

Data: `results/dimed_errors/errors_44runs.npz` (E = per-photo signed e, 4,325 photos x 44 runs; no NaN).

- **Size error M** = mean |e|: photos equal within place, places equal within set, sets equal (3.1).
- **Places.** Stored labels: NYUv2 654 (photo = place), KITTI 28, ETH3D 10, iBims-1 100 (photo = place), DDAD 1,000 (photo = place), DIODE 20, HAMMER 7. Table 4 prints NYUv2 (157) and DDAD (50); those counts come back exactly from section 3.1's blocks (NYUv2 photo number // 8 -> 157, DDAD frame number // 80 -> 50). So the stored labels are the S5 "every photo its own place" labels, not Table 4's.
  - Primary for Table 3, the two pair sentences under it and S1 first paragraph (S5 lists them): stored labels (photo = place on NYUv2, DDAD, iBims-1), for the point **and** the redraw.
  - Alternative (point only): section 3.1 blocks for NYUv2/DDAD.
  - Primary for S1 second paragraph (common origin; not in S5's list, intervals redraw models): section 3.1 blocks for the gain weighting.
- **Line / average error.** A line's per-photo e = mean of its members' e. An average of k lines = mean of the k line e's (lines equal). Only per-photo e exist, so averages are of signed per-photo e.
- **Members.** The unsuffixed default run for each model named: moge2, moge3, metricanything_pointmap, unidepth_v2, unik3d, foundationgeo, depth_pro, depthpro2 (= "Depth Pro 2 L", Table 5). Largest Depth Pro 2 = depthpro2_h. True camera: the `_withK` runs; MetricAnything depth-map = metricanything_depthmap; Metric3D v2 = metric3d_v2; DA3 = da3_metric_withK; DepthVLM = depthvlm_withK. Alternatives: MoGe-3 = moge3_vitg (Table 3 rows), Metric3D v2 = metric3d_v2_vitg_withK (S1 seventh line).
- **Table 3 rows:** mean over all C(4,k) choices of M(average of the k lines).
- **Gain of the added line** (primary): 100 (1 − row_k / row_{k−1}). Alternative: mean over all (k−1 choice, added line) of 100 (1 − M(S+l)/M(S)).
- **Pairs under Table 3:** 8 models; same-line pairs (5) and different-line pairs (23) by Table 3's lines. Primary: 100 (1 − mean_pairs M(pair avg) / mean_pairs ((M1+M2)/2)). Alternative: mean of per-pair gains. Unknown camera.
- **S1 first count:** lines MoGe {moge2, moge3, MA point map, FoundationGeo}, Uni {UniDepthV2, UniK3D}, Depth Pro {Depth Pro, Depth Pro 2}; unknown camera; gains 1->2 and 2->3 as for Table 3.
- **S1 seven lines, true camera:** gain 6->7 = 100 (1 − M(all 7) / mean over the 7 choices of 6). Without HAMMER / DIODE / both: drop the set(s), sets equal, same draws.
- **Intervals:** 95% percentile, places redrawn with replacement within each set, the same draw for every model/combination; 10 seeds x B = 1,000; lo/hi = mean over seeds, lo_sd/hi_sd = SD over seeds. Not exact (all sets pooled).
- **Common origin (L455):** from the paper (pair gain against the better member, picked per set; label coefficient in points per SD of the label; models redrawn) plus, for what the paper leaves out, `experiments/R2/PROTOCOL.md` A3 (frozen before running): checkpoints = the 19 unknown-camera runs (18 published + MoGe-2; metric3d_v2 and metricanything_depthmap excluded as true-camera-only per S1 / Table 5 caption); per-set gain = 100 (1 − M_s(pair avg) / min(M_s(a), M_s(b))), averaged over the 7 sets; regression by OLS over the 171 pairs: gain ~ 1 + ratio (worse/better overall M) + M_better + M_worse + correlation + label, where correlation = Pearson of photo e within each set, averaged over sets; value = label coefficient x SD (over pairs) of the label; interval: redraw the 19 checkpoints with replacement, pairs of distinct models weighted by count products (WLS). Families: sizes go with their model; Depth Pro and Depth Pro 2 one family. Scenario 1: MoGe {MoGe-2 all sizes, MoGe-3 both, MetricAnything}, UniDepthV2, UniK3D, FoundationGeo, Depth Pro. Scenario 2: FoundationGeo in MoGe. Scenario 3 ("line table fixed first" = LINES_SPEC.md table at 5037f68): MoGe incl. FoundationGeo, Uni = UniDepthV2 + UniK3D, Depth Pro. Alternatives: gain ~ corr + label only; stored places; photos equal within set (R2 header).
- **L93 encoder-family rows:** need each model's encoder family (not in the paper, not in the data, not in any pre-run spec found) and the correlation measure (not defined). Status cannot.

## Results (primary readings; full detail in recomputed.json, raw in raw_values.json)

Scripts: `recompute_g03.py` (CPU, ~7 s; writes `raw_values.json`), `build_output.py` (writes `recomputed.json`). Intervals: 10 seeds x B = 1,000; mean of ends over seeds (SD over seeds in recomputed.json). A loop-based re-implementation reproduced Table 3 row 4 (.1012, ~[.089, .114] at B = 400).

| id | value | alternatives (point) |
|---|---|---|
| L216.2 row 1 | .1413 [.1281, .1547] | block places .1415; moge3_vitg .1405 |
| L217.2 row 2 | .1176 [.1050, .1310] | .1177; .1170 |
| L217.3 gain 2 | 16.78 [14.66, 19.07] | per-choice mean 15.47 [12.85, 17.96]; block 16.83 |
| L218.2 row 3 | .1070 [.0946, .1204] | .1070; .1066 |
| L218.3 gain 3 | 9.00 [7.52, 10.76] | per-choice 8.47 [6.75, 10.25]; block 9.05 |
| L219.2 row 4 | .1012 [.0889, .1147] | .1011; .1008 |
| L219.3 gain 4 | 5.50 [4.45, 6.77] | per-choice 5.21 [4.02, 6.49]; block 5.54 |
| L221.1 MetricAnything alone | .1122 | block .1122 |
| L221.2 largest Depth Pro 2 alone | .1082 | block .1078 |
| L221.w1 (kind A) | 3 | nearest row to .108 is row 3 (.107) |
| L225.1 same-line pairs | 6.43 [5.41, 7.63] (pooled) | mean of per-pair gains 5.84 [4.91, 6.98] |
| L225.2 different-line pairs | 16.09 [14.16, 18.12] (pooled) | per-pair 16.13 [14.22, 18.13] |
| L225.w1 | 4 | all added-line gains k = 2..4 have lower end > 0 |
| L453.1 first count, gain 2 | 17.55 [14.78, 20.61] | per-choice 15.57; block 17.60 |
| L453.2 first count, gain 3 | 9.48 [7.25, 12.11] | per-choice 8.41; block 9.53 |
| L453.3 K, seventh line | 1.48 [1.06, 2.02] | per-choice 1.21; m3d vitg 1.48 |
| L453.4 ... without HAMMER | 2.51 [1.86, 3.27] | per-choice 2.36; vitg 2.50 |
| L453.5 ... without DIODE | 1.14 [.74, 1.68] | per-choice .80; vitg 1.17 |
| L453.6 ... without both | 2.30 [1.53, 3.21] | per-choice 1.85; vitg 2.34 |
| L453.w1 / L453.w2 | 3 / 7 | from the grouping rules |
| L93.w1 / L93.w2 | 8 / 4 | from the paper's lists, runs present in the npz |
| L455.1 label coef, scenario 1 | 0.19 [-2.72, 5.48] | corr+label only -4.90 [-13.84, 2.59]; stored places 0.13; photos equal -0.07 |
| L455.2 scenario 2 | -2.94 [-6.66, .54] | corr+label only -6.82 [-14.98, -.86]; -2.97; -2.96 |
| L455.3 scenario 3 | -2.54 [-6.88, 2.12] | corr+label only -8.98 [-16.16, -1.11]; -2.58; -2.45 |
| L93.1-L93.10 | cannot | encoder families and correlation measure not given |

## Ambiguities
- Stored place labels: NYUv2 654 and DDAD 1,000 (photo = place) instead of Table 4's 157 and 50. Section 3.1 blocks give 157 and 50 exactly. The other five sets match Table 4.
- S5's photo-as-place exception: point and redraw (primary), or redraw only (alternative). The difference is small.
- Gain of the added line: ratio of row means (primary) or mean of per-choice gains (alternative). The alternative is lower by .3 to 3 points.
- Pairs under Table 3: pooled ratio (primary) or mean of per-pair gains (alternative).
- Which size of each model is a member: unsuffixed default runs are primary.
- L455: almost the whole method is outside the paper. It is filled from R2 PROTOCOL A3. The result depends strongly on the covariates (the corr+label-only form shifts it by 4 to 6 points).
- L93: not recomputable (see recomputed.json, cannot_reason).

## Files read
- reports/PAPER_DRAFT.md (lines 1-130, 150-153, 195-245, 268-290, 440-530; grep for model names)
- audits/A1_replication/LIST.md (lines 1-36), LIST.json (36 rows), recompute/TASKS.json (G03_lines)
- results/dimed_errors/README.md, results/dimed_errors/errors_44runs.npz
- experiments/X6_claim1/LINES_SPEC.md (version at 5037f68 "before any number", plus spec-only diff of 8f11d1b: clock time only)
- experiments/R2/PROTOCOL.md (lines 1-14, Block A, frozen before running)
- grep hits only: experiments/X6_claim1/PROTOCOL.md, experiments/R1/PROTOCOL.md, MASTER_RESEARCH_PLAN.md, RULES.md, experiments/X13_small_model/allowed_and_known.md (first 5 lines plus DINO/encoder hits)
- file-name listings only, not opened: experiments/X6_claim1/, experiments/X6_claim1/lines/*, file-name grep lists
