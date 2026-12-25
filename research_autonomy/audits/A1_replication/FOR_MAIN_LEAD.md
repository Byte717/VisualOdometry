# A1: corrections for paper draft 10 (for the main lead)

These come from the blind replication of every number (RESULT.md). The headline numbers hold: abstract 20 of 21, contributions 11 of 11, Tables 1, 3, 4, 7, S1–S3 and S7 in full, Table 5 32 of 33. **No verdict changes; one claim's wording does (HAMMER, item 6a).** Line numbers refer to PAPER_DRAFT.md at 3060e39. Every value change in part A was confirmed by a fresh agent who tried to refute it with its own computation (`verify/`). Evidence for every row: `diagnose/<group>/DIAGNOSIS.md`.

## A. Printed values that should change

1. **Table S5, "What is left, %"** (line 585): iBims-1 **90 → 91**, DDAD **81 → 84**. Line 99: "81% on DDAD" → "84% on DDAD".
   - Cause: the source divided an area in the turned camera's plane by one in the stored photo's plane, so the foreshortening counted as lost field.
   - The share of the stored photo's pixels inside the cut is .9137 and .8397. The project's own real-loader check (X16 CHECKS.md) already had these.
   - Caption (line 580), recommended: "What is left: share of the stored photo's pixels that lie inside the cut (median over photos)."
   - Source records: NUMBERS N535 .90 → .91 and N536 .81 → .84.
2. **Table S4, "Misfit that matters, pixels"** (lines 554–563): NYUv2 **55 → 57**, KITTI **5.9 → 6.3**, DDAD **5.5 → 5.8**, RELLIS-3D **8.5 → 8.7**, ETH3D **36 → 37** (least certain; 36.6 to 37.8 by rule), FIORD **50 → 52**.
   - Cause: the source interpolated the stored size curve by a straight line in log pixels. The curve is nearly proportional to the shift, so that rule overpredicts held-out grid points by about 25% and puts the crossing low.
   - Caption (line 550): add "with moves of 1, 2, 4, 8, 16, 32, 64 and 96 pixels and a straight line in log pixels and log scatter between them."
   - Follow-ons: line 253 "only from 55 pixels on" → "57"; line 566 "There 8.5 pixels up or down would matter" → "8.7", and "(a share of .31 of the place part" → ".28". This is still above the .25 border, so "would hold only just" stays.
   - Leave the planted "Size 1" column as it is. No outcome word changes. X14's units.json is frozen evidence; record the correction separately.
3. **"to within .0005 (middle photo)" → ".0006"** at line 621 and line 354.
   - The middle-photo gap is .000515 for MetricAnything and FoundationGeo-1.1 with unknown camera; the source printed its maximum to 4 decimals.
   - The pre-registered bound (.002) is met with a wide margin.
4. **Table S6, last row** (line 604): it counts photos equally, which breaks section 3.1's rule. That makes it inconsistent with "the whole difference of −.082 … +.083" at line 611, which counts drives.
   - Either change the row to the drives-equal values: "| *MoGe-2, mean signed error on KITTI* | −.179 | −.097 | +.005 | −.079 |".
   - Or keep it and label it "photos counted equally".
   - Source records: N543, N544.
5. **S3, line 478:** "(7 to 11% of the views)" → "(4 to 8% of their views; 7 to 11% over each whole family, training places included)". The 7 to 11% are family-wide shares. At the held-out places they are 7.9, 7.8 and 3.7%.

6a. **S8, line 651, and line 297, HAMMER "all … too far"** (found after the team lead flagged the `_withK` trap, A2 #2).
   - The source (`code/x16/same_photos.py:43`, N558) selects true-camera runs by suffix. It misses MetricAnything's depth-map model and the base Metric3D v2, which DIMED stores without the suffix and which sections 3.2 and S1 count as true-camera models.
   - The 23 runs the text names (MoGe-2, the 18, and four models only with the true camera) give 22 too far, with MetricAnything depth-map at **−.144**, and a middle run of **+.210** (not +.242).
   - Line 651: "All 23 … come out too far on HAMMER (the mean signed error is +.104 at least and +.242 for the middle run)" → "Of the 23 …, 22 come out too far on HAMMER (+.104 at least among them, +.210 for the middle run of all 23); MetricAnything's depth-map model comes out too near (−.144)".
   - Line 297: "where all runs with the true camera come out too far" → "where all runs with the true camera but one come out too far".
   - A fresh refuting agent confirmed this (`verify/V8_hammer_selector/`); MetricAnything's depth-map run is too near in all seven scenes. `code/x4_constant.py:20` already lists both unsuffixed runs as true-camera runs.
   - Recount N558 and N566 with the section 3.2 set. If instead all 25 true-camera runs are meant, the middle stays +.242, but the count is 25 and the smallest is still −.144.

6b. **Line 359 and S4 (line 505), locked ETH3D photos.** "in one case with all 81 of them" → "in at least two cases with all 81 of them".
   - Reason: D104 also records the project's own old archive average of Metric3D on all 454 ETH3D photos (.117, `accuracy.csv`), besides the five-model check.
   - In S4's "Locked photos", add: "and an old average of Metric3D over all 454 ETH3D photos from our earlier archive (D104)".
   - Found by the process-fact check; the other 14 process facts match their records (RESULT.md, addendum b).

## B. Counts that hang on one draw (wording; the printed values are right under the frozen rule)

6. **Abstract (line 16) "uncropped, 1 of 3 rerun leads is clear"** and line 353.
   - UniK3D-L's lower end on whole photos is −.0068 in the frozen draw. It is above 0 in about 78% of repeated draws (466 of 600), and then the count is 2.
   - Suggest: "… 1 of 3 rerun leads is clear and a second (UniK3D-L) lies on the border."
7. **Line 298, "above it in 18 of 20 repeats of the draws"** → "in about four of five repeats of the draws (18 of 20 in the first batch; 466 of 600 in a larger one)".
8. **Line 374, "With a constant of its own for every model, the same two stayed clearly ahead."** Add: ", and UniK3D-L (10.2% [.1, 19.0]) was on the edge." Its printed interval excludes 0, so a reader counts 3.
9. **Line 257, upper end 18.9** (optional): 400,000 draws converge to 19.2, and none of 40 other seeds gives 18.9.
10. **Line 291 and Table 5 note, "five become three … UniK3D-L right on the border":** correct as printed. It is noted here only because a mean over draws gives four.

## C. Method sentences to add (no value changes; each was a real ambiguity for a blind reader)

11. **Intervals in general** (section 3.1, line 79): add the number of draws (4,000 or 10,000 in the sources) and "percentile interval". Several counts above depend on it.
12. **Own constants** (lines 285 and 287; also 5.4's 4.2% [.6, 8.5] and 2.5% [−1.5, 6.3]): "fitted on the other benchmarks (the value k with the lowest mean |e + k| there, places and sets counted as for the gain) and fitted again in every draw of the interval". Held fixed, the intervals are narrower.
13. **Line 257:** "the root mean square error of a set, averaged over the ten sets, was lower for the average (.131) …". Under the other aggregation the values are .157, .183 and .184, and only ZEDD's removal opens the interval.
14. **What an "average" is:** Table 1 scores the averaged log-depth map. The 5.1 average of five, TUM-Ref (lines 169 and 592) and S8 use the mean of the members' signed errors; only line 649 says so.
    - At lines 169 and 592 add: "here an average is the mean of the four members' signed errors".
    - The averaged map gives 24.6% on cut TUM-Ref, not 25.2%.
15. **S6, line 536:** "a share of its own from 0 to 1 … (MoGe-2 and the mean of the other four each at 0, .25, .5, .75 and 1; ten runs of 10,000 draws)".
    - With one common share, every single run keeps its lower end above 0. So "on the edge" rests on the per-model reading.
    - For the first count: "… in single runs of 10,000 draws), but it had let MoGe-2 and the average that contains it follow by unrelated shares …". The source's 1.17 comes from MoGe-2 moving while the average stood still, not the reverse.
16. **S1, line 455 (common origin):** state the regression: 171 pairs of 19 checkpoints, photos equal within a set, and three accuracy terms. Also state that Depth Pro and Depth Pro 2 are separate families in the first two labels. With the ratio term taken from overall errors, the three values are .9, −2.3 and −2.5, all with 0 inside. The paper's "We draw no conclusion" is right; keep it.
17. **S4, line 509 (the odds):** state that each old set in turn stands for the new set of its kind, with the plan's numbers of places and 2–3 photos per place. With places pooled or all photos averaged, the claim would almost never hold. Only DDAD ever passes among the truck sets.
18. **S5, line 524 (power):** "a gain of 5% over our average (paired test, two-sided at 5%, spread divided by the average's error)". Measured over the single model instead, the range is 248 to 2,254.
19. **S8, line 611:** "−.028 and −.012 (whole photo, no turn), the turn +.016 and −.002 (cut photo, 3,600 tokens)".
    - Line 613: name the bands (0–8, 8–12, 12–18, 18–30 m and beyond).
    - In 1-m bands the harm of the constant ends near 14 m, not 12.
20. Optional:
    - Line 225: add "(means of the gains of the 5 and the 23 pairs)"; pooled, the same-line gain is 6.4.
    - Line 351: "3 to 4%" → "3.5% in the middle pixel and 3.8% on average".

## D. Outside the paper

- **Base data verified (A1b, PASS):** `errors_44runs.npz` equals the public DIMED per-photo files at 4e0fb8cb to 2.2e-16 in all 44 × 4,325 cells (`A1b_public_source/RESULT.md`). The paper may say so where it cites the source of the per-photo errors.

- `results/dimed_errors/README.md`: the stored place labels `pl` hold one place per photo on NYUv2 and DDAD. Section 3.1's blocks (8 photo numbers; 80 frame numbers) give Table 4's 157 and 50. Every replicator had to rebuild them.
- NUMBERS rows to update with A1–A4: N535, N536, N543, N544 and N613 (".000515"). The frozen experiment records stay as they are.
- **Not checked by A1:** Table 2 and the 5.2 measurements (closed sets, raw files not on the Mac), and process facts held only in DECISIONS.md. These keep their present status.

## E. Method card (A1-I1, PASS)
`I1_method_fields/CARD.md` gives ten method sentences (F1–F10). With them in draft 11, every admissible reading the blind replicators took is fixed: 367 readings that change a digit, on 231 rows.

Six verdict words flip under a reading that the text now permits. Each is closed by one sentence:
- **Paired draws:** Table S7 "whole minus cut" and line 298.
- **Name the camera:** line 647.
- **Own-constant criterion:** UniK3D-L's 10.2 [.1, 19.0].
- **Aggregation:** line 257.
- **S1 covariates.**
- **"Exact" means all nⁿ multinomial redraws:** Table 4 HAMMER c_place [.04, .94], on which the abstract's "five of seven" rests.
