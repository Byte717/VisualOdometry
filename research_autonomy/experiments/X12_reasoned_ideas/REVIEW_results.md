# Review of the Stage A results page and of the E28 list
Written 2026-12-23 by a checker who wrote neither. Checked: `RESULTS.md` (sha256 e8bcecdb...), `E28_DEPENDENT.csv` (9e4d41cc...), against `SPEC.md` (149e840d..., unchanged). This is a check of finished numbers, not a new test. All records are **exposed** (used many times before): a screening result, no claim about new data. No file but this one was changed.

## Verdict: not ready yet; the numbers hold, some text does not
- **All verdicts of Stage A hold.** My own code gives the same values. Nothing is called closed that `SPEC.md` does not close.
- **`RESULTS.md` needs seven repairs** (next part). None changes a verdict.
- **`E28_DEPENDENT.csv`:** every number I traced is right at its source, but 4 of 20 drawn rows hold a faulty cell and one row is missing. By the letter of `SPEC.md` 4.4 ("more than one wrong or missing row: the list is redone") the lead has to rule.

Words: U / K = camera unknown / given. Raw = no rescaling with true depth. H = change of the plain photo's size error. Z = fall of the zoom error. [a, b] = 95% interval, whole scenes or places redrawn.

## Must be repaired
1. **Line 103, wrong sign rule.** "+ = R158 better" is false for the last column (aligned AbsRel, change): there minus is better (Booster .03918 to .03843). The same holds for "+0.0007" of role final in line 117. *Write:* "+ = R158 better, except in the last column and for raw AbsRel, where minus is better."
2. **Line 72, a reason given as fact.** "NYU is hit hardest because its stretch is learned only from sets that lag (factor 1.37)." NYU loses most even with a small stretch. At A(0.25) its factor is about 1.09 (calculated) and Z is -0.030, the other four sets +0.006, +0.003, +0.009, -0.000. At A(0.5), about 1.18, near KITTI's full 1.15, Z is -0.065. *Write:* "NYU is hit hardest mainly because its guess already follows more than 100%; its large factor (1.37) adds to this."
3. **Line 72, a gap in the reasoning.** "A stretch suits a lagging guess only" does not explain why A(1) does nothing for ETH3D (share 85%) and harms DIODE outdoor (89%), which lag too. Likely, not proven: with the camera given, their crops already come out too far (+0.023 [-0.043, +0.088] and +0.043 [+0.008, +0.077]), and the lag partly cancels this. Also "ETH3D lags less" is not true for MetricAnything (87% against KITTI's 89%). *Say* that the share alone does not explain these two sets.
4. **Line 75, blur: known evidence is left out.** The same E020 records hold a blur test. Blurring the whole photo by the 1.5x factor moves the depth of ViT-L by .009 on average (U) and .004 (K) (quoted, `summary.txt`; `E020_AUDIT_REPORT.md` calls the zoom effect "not an interpolation artefact"). By set, U, averaged by me: NYU .010 (signed -.005), KITTI .008 (signed +.001), against signed zoom errors of +.048 and -.119. So blur is an unlikely main cause for **depth**. The focal guess was not stored in that test, so for the **share** blur stays open.
5. **Line 65, two interval ends** (ViT-B, share): NYU [109, 120] must be [110, 120] (109.60); ETH3D [74, 92] must be [75, 92] (74.54).
6. **Lines 123 to 128, behind the newer files.** (a) `E28_trace.md`, "Corrections", now has MoGe-3 as LIKELY, and for MoGe-2 only "a short focal" as settled. (b) The list has been written, so "is being redone" is out of date. (c) "About 3,400 (quoted)" is calculated (3,405 to 3,430 px); only the 2,000 px is quoted.
7. **Line 125, a ruling that is not named.** By the letter of `SPEC.md` 4.3 the gap 0.117 against 0.357 would be NOT SETTLED: the paper names no cause and says it used the official focal. Metric3D's ETH3D numbers would then stay out of every ranking. The lead ruled LIKELY (D108). The page must say that this is a ruling, and whether the ranking rule applies.

**In the E28 list and trace:**

8. **"Five of 18 become three" hangs on the random draws.** UniK3D over MoGe-2, U, raw, public DIMED errors without DIODE: 11.5%, low end -0.3 in the list. Mine: +0.1 with 4,000 draws, -0.09 with 60,000; six blocks of 10,000 gave -0.24 to +0.08. *Write:* "three, with UniK3D right on the border."
9. **Faulty cells and a missing row**, see "The list" below.

## 1. Own recalculation: agrees
Own code from `records_*.jsonl` of E020 (191 photos, 5 data sets, short side 384 px) and from the S12 `per_image.csv`. Calculated, raw, U.

| Quantity | NYU | KITTI | ETH3D | DIODE indoor | DIODE outdoor | Z |
|---|---:|---:|---:|---:|---:|---:|
| ViT-L, H of A(1) | +4.2% | +16.2% | +31.4% | -20.7% | -13.0% | -0.0199 |
| ViT-L, H of B, DIODE at 1321 px | +59.0% | -36.7% | +9.3% | -16.6% | -12.9% | -0.0060 |
| FoundationGeo, H of A(1) | +27.1% | -8.4% | +55.9% | -12.3% | -18.4% | -0.0254 |
| FoundationGeo, H of B, DIODE at 1321 px | +30.9% | +73.6% | +3.6% | -2.3% | -0.4% | -0.0286 |
| ViT-L, share followed at 1.5x | 112% | 67% | 85% | 62% | 89% | |
| FoundationGeo, share followed | 117% | 52% | 78% | 62% | 52% | |

- With DIODE at 886.81 px, Z of B is -0.0155 (ViT-L) and -0.0090 (FoundationGeo).
- All four models: points equal `stage_a_a.json` to 2e-15 once the rounded 0.3988 of `SPEC.md` is used. The ends of the 112 intervals per model that I compared lie within 2.1% of the interval's width (1,500 own draws).
- The writer's extra numbers (signed zoom errors, enlarging factors 1.24 and 1.54, averages without NYU) agree too. They now have a second check; line 138 may say so.
- **E76, Booster**, 24 scenes, 1,728 tokens, U, raw, in ln:

| | mine | page |
|---|---|---|
| G, whole gain | +0.0174 [-0.0007, +0.0356] | +0.0174 [-0.0004, +0.0353] |
| O, offset part | +0.0162 | +0.0162 |
| P, per-image part | +0.0012 | +0.0012 |

The two roles, 3,600 tokens and K agree as well.

## 2. `RESULTS.md` against the json files
- 590 table numbers compared by script: all right but the two ends of point 5. The single numbers in the text of sections 1, 2 and 4 agree.
- The two programs: 1,973 points equal (largest gap 1.1e-12), 1,700 interval ends within 2.2%, 159 verdicts equal, 23 sentences of which 2 differ in a last digit. This is what the page says. D109 in `DECISIONS.md` says 2.8e-14 and "sentences equal"; the page is the more exact one.

## 3. Sentences: smaller points
- **Line 2:** the shares and signed zoom errors (lines 57 to 70) come from the writer's own script, not from `stage_a_a.json`. Their intervals use a t formula on scene means, not redrawn scenes as line 20 says. Line 138 should name the shares too.
- **Line 16:** the size error is given as in E020. For E76 it is the median of ln(predicted / true).
- **Line 46, "the firm part is Z":** all 40 NYU crops lie outside the stretch between the two stored points (A(1): by 0.19 in ln, median). NYU's part is therefore extrapolated. The verdict does not hang on it: the other four sets alone stay under 0.02 for ViT-L.
- **Line 45, "mean D is not above 0":** true of the point values; the intervals reach +0.012.
- **Line 47:** "response 0.82 and 0.70" is not explained.
- **Not on the page and not said there:** the slope beta3 beside the zoom beta (0.836 and 0.816 for ViT-L), N3 without DIODE, one common offset for all sets, the other verdict shares of the made-up worlds.

## 4. The list `E28_DEPENDENT.csv` (164 rows)
**20 rows**, Python `random.Random(20261223).sample`: A08 A11 A12 A18 A20 A26 A27 B02 C01 E05 E11 F02 G13 G17 G18 G19 G20 H02 H03 H04. Each source was opened. Every quoted number I checked stands there. Faulty cells:

| Row | Fault |
|---|---|
| G13 | says 3 models; the table has 5 |
| G19 | surface angles (`normal_err_deg`) are scored with the stored camera also when the model gets none (`d001_main.py:101, 139`; `depthModelMax/v4/evaluation.py:71`). So mark F is needed for the angles in the U rows too |
| G20 | the weight of DIODE should read 80 of 200 photos |
| F02 | the rows without a camera end at line 864, not 869; DA3 and Metric3D (4 rows each) are missing from its models |

**Missing rows, three searches:**
- `research_autonomy/results` and `experiments` (X6, X11, X13 not opened): no missing report. Not named, beside reports that are: `R1/r10_dimed.json`, result files in `R3_explore`.
- `reports/` and `research_pmcn/`: no missing report. Not named: `research_pmcn/results/summary.json` and two curve files (beside `PMCN_REPORT.md`).
- `DepthModelMax_Research/`: **one missing row.** `campaigns/v6_development_20261216/src/report_template.md`, lines 15 and 64: five-set means with DIODE, 200 photos, raw, U / K: ViT-L 0.1186 / 0.1000, FoundationGeo 0.1304 / 0.0996, with "best or tied" as conclusion. Marks F (K only), D, C. The trace counts V6 files, but the list has no V6 row.

**Other cells.** The value without DIODE is blank, with no "not computed", in A20, A26, C05 and 33 rows with K (for example A21, C03, H05). The line numbers for the paper draft fit its last committed version, not today's changed file; the list should name the version.

My view: these are faults of labels. No number, source or conclusion changes. Repairing the cells and adding the row would be enough, but the rule in 4.4 is strict and the choice is the lead's.

## 5. Numbers without DIODE: agree
Own code on the stored per-photo errors of the public DIMED benchmark; six sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), size error, raw, exposed. All points are equal; interval ends agree within about 1 point.

| Gain in % (+ = better) | Camera | With DIODE, printed | Without, mine | Without, list |
|---|---|---|---|---|
| One constant over MoGe-2 | K | -15.3 | -17.2 [-23.1, -12.8] | -17.2 [-23.0, -12.8] |
| Largest Depth Pro 2 over MoGe-2 | K | 8.8 [-6.0, 21.0] | 8.9 [-9.4, 23.7] | 8.9 [-9.7, 23.4] |
| Average of five over MoGe-2 | K | 10.0 [.8, 17.4] | 5.9 [-5.7, 14.7] | 5.9 [-5.8, 14.7] |
| Average of five over MoGe-2 | U | 33.3 [27.2, 38.9] | 34.4 [27.1, 41.0] | 34.4 [27.5, 41.2] |
| Average of five over the largest Depth Pro 2 | U | 12.8 [2.9, 22.7] | 11.2 [-1.0, 22.4] | 11.2 [-1.2, 22.4] |

- 0 of 18 runs are shown better than MoGe-2 with the true camera; this stays. The gain of the average of five with the true camera is **no longer shown** without DIODE. That is the one main sentence that changes.
- Points only, also equal: average of five over the chosen model 28.5 (U); errors by number of lines .131, .109, .099, .093 (U); seventh line 1.1, and 2.3 without HAMMER (K).
- Seen only by running the writer's script again, not with my own code: the pairs, Table 4, narrow lenses, trained network, average of four over MetricAnything plus a constant, K40.

## Not checked, and my slips
- Not checked: sources of the other 144 rows; the quotes from outside papers; which DIODE focal is right; row A21 (its source file lies in a closed folder).
- Slips: my interval run took 3.3 minutes, over the limit of one. I printed a few stored averages of the Mac campaign that include photos of the three closed ETH3D scenes (the `eth3d` and `pooled` entries of `focal_shrinkage.json`, one row of `other_metrics_unknown.md`). No single photo was shown and none of these values is used here.
- The two Stage A programs were not run. My scripts lie in the scratch folder `x12_review_results`.

## After the review
Written 2026-12-23 by the agent who repaired the files; I wrote neither the page nor the list, and the reviewer has not seen these changes. I checked each point on the record before I changed anything. The two Stage A programs were not run again. **No verdict and no mark changed.** My scripts lie in the scratch folder `x12_repair_after_review`. "Calculated" below means: by my own code from stored records, exposed.

**"Must be repaired"**

| Point | Done or rejected | Why, and what was done |
|---|---|---|
| 1, sign rule | done | right. Calculated (Booster, 24 scenes, U): aligned AbsRel .03918 to .03843, so minus is better. Line 117 repaired too |
| 2, why NYU is hit hardest | done | right. Calculated, ViT-L: factors at A(0.25) are 1.09 for NYU and 1.04 to 1.06 elsewhere; Z -0.030 against -0.000 to +0.009 |
| 3, share does not explain ETH3D and DIODE outdoor | done, with a firmer reason | right. The page now gives a measured fact first (raw, U to K, ViT-L): the true focal does not lower the zoom error there (0.091 to 0.089; 0.082 to 0.085). Your reason (the lag cancels an opposite error) stands beside it as a guess. In ViT-B and FoundationGeo the true focal does lower it; the page says so |
| 4, blur | done | right; calculated again with the same result (signed KITTI: +.002 by scenes, +.001 by photos). For the share, blur stays open |
| 5, two interval ends | done | right: 109.60 and 74.54 in `stage_a_a.json` |
| 6, behind the newer files | done | right in (a), (b) and (c) |
| 7, ruling not named | done in part | right. The page and `E28_trace.md` now name D108 as a ruling and give the letter of 4.3. **Whether the ranking rule applies I cannot decide**; it is marked open for the lead. The page ranks nothing with these numbers |
| 8, "five of 18" | done | right. Six runs of 20,000 draws: low end -.24 to +.14. Written: "three, with UniK3D right on the border". Depth Pro 2 L stays below 0 in all six (-.23 to -.43) |
| 9, faulty cells, missing row | done, one part rejected | G13, G19, G20 repaired; F02 see below; V6 row added (G27, and T49 in the trace) |

**F02, partly rejected.** The end line 864 is right. DA3 and Metric3D do have 4 rows each, but these hold no score ("not applicable" without a focal), so they are named as such. One fault more: `consolidated/accuracy.csv` has no column for surface angles at all. Mark F in F02 was therefore wrong; the angles stand in `reports/v5_recovery/accuracy.csv` (F18) and its copy (F22). T07 in the trace had the same fault.

**Smaller points (section 3)**

| Point | Done or rejected | Why |
|---|---|---|
| Line 2, own script | half | the shares **are** in both json files (`beta_k1.5`), with intervals by the frozen rule. The page had printed its own; it now has the stored ones. The signed zoom errors and enlarging factors do come from the writer's script; lines 2, 20 and 138 say so |
| Line 16, E76 size error | done | right (`SPEC.md` 1.3) |
| Line 46, Z of NYU read off outside the stored points | done | right: all 40 crops for A(1) and for B at 1321 |
| Line 45, mean D | done | right: "point value", upper ends to +0.012 |
| Line 47, 0.82 and 0.70 | done | explained as the share of a zoom that the made-up guess follows |
| Not on the page | done | added as "described only": beta3, N3 without DIODE, one common offset, the other verdict shares |

**The list: more faults than you found.** I looked for the same kinds of fault in the other rows.
- **21 rows have a repaired label** (yours are G13, G19, G20, F02). Most named the wrong or too few models: E19, F05, F06, G01, G08, G09, G12, G21 to G25. F01: wrong first line. F22: mark F where K or angles. B04: more rows of `NUMBERS.md`.
- **A21 and B02 had the wrong camera.** The gain -4.2 [-5.6, -2.3] is with the camera **unknown**. "Known camera" in the committed `NUMBERS.md:470` was a wrong label (`reports/draft_check/results.md:47`). So it does not hang on the focal. G24 also holds scores without the camera only.
- **All 143 blank cells** for the value without DIODE are filled: 91 "not computed", 29 "DIODE alone", 9 cannot be taken out or do not apply, the rest point to a value already in the list.
- Named now: the version of the paper draft (commit f257998) and the data files beside the reports.
- **By `SPEC.md` 4.4 the list has to be redone, and this repair is not that.** Nobody has drawn new rows from the repaired list. Not checked again: marks, weights and conclusions of groups C, D, E, H and I.

**Open, for the lead**
1. Is the repaired list enough, or is it redone with a new random draw (`SPEC.md` 4.4)? After a second round of faults I would at least want the new draw.
2. May Metric3D's ETH3D numbers be used in rankings (4.3 against D108)? Until then I would leave them out.
3. D109 says "2.8e-14" and "sentences equal". My count: largest gap 1.1e-12, and 2 of 23 sentences differ in a last digit. `DECISIONS.md` is not mine to change.
4. The paper draft was changed after the list was written. Its new numbers (N333 to N372, some with the true camera and DIODE) are not in the list.

**My slips.** Two searches printed summary lines with averages over old sets of 200 photos; 9 of these photos lie in the three closed ETH3D scenes. No single photo was shown and none of these values is used. The notes of `draft_check` and the changes in `NUMBERS.md`, which I read for A21, quote file names and a few numbers of the main test; I did not open its folder.
