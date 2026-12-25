# A1: frozen list of the numbers of paper draft 10, for blind replication

**Frozen before any recomputation.** Source: `research_autonomy/reports/PAPER_DRAFT.md` at commit 3060e39 (last change to the paper: 8089f15, "Paper draft 10 finished"), sha256 of the paper `bd938390f18cdf3d774272b7f47bfa2662a8a87254d9a0eb234aba2bda18b6c3`. The machine-readable twin of this page is `LIST.json` (same rows, same values); both are committed together and their sha256 values are reported to the team lead.

## How the list was made
1. `tools/extract_numbers.py` took every number printed in the body of the paper (HTML comments, the reference list and Appendix A left out; names that hold digits, such as MoGe-2, NYUv2, Table 4, section 5.5 and citations, masked). A value directly followed by an interval `[lo, hi]` is one row. A table cell is one row, named by table, row and column. Row ids are `L<line>.<k>`, the k-th number on that line of the paper.
2. Eighteen agents, one per stretch of lines, read the paper (not NUMBERS.md, not code, not result files) and gave every row a kind, a description in recomputable terms and, where a row repeats another, the id of the row it repeats (`dup_of`). They also added rows for counts written as words ("five", "none", "on six of the ten sets"), with ids `L<line>.w<k>`.
3. The lead of this audit merged, checked and froze the rows.

## Kinds
| Kind | Meaning | Recomputed? |
|---|---|---|
| R | a result of the paper computed from stored per-unit data (errors, gains, c, c_place, RMSE, cuts, shares, intervals, and counts derived from them) | yes |
| C | a count or measured value from the project's own records or procedure | yes, from raw records where they exist |
| A | arithmetic checkable from numbers stated in the paper | yes, by calculation |
| M | method parameter, rule, threshold, setting | no: listed, not a result |
| L | value quoted from another paper or a maker's document | no: no internet in this audit |
| T | structural or trivial (numbering, names, dates, "above 0") | no |

## Tolerances (fixed here, before any recomputation)
Let u be the unit of the last printed digit (7.9 → .1; .0407 → .0001; 338 → 1; −.0 → .1).
1. **Point values** (kinds R, C, A) agree if |recomputed − printed| ≤ 0.55 u, that is, they agree to the printed precision (the extra .05 u absorbs ties at the rounding edge). Counts must therefore match exactly. Where the paper itself says "about", "nearly" or "roughly", the tolerance is max(0.55 u, 5% of the printed value).
2. **Interval ends from redrawn places** (bootstrap): the replicator computes the 95% percentile interval with at least 10 independent seeds of B = 1,000 draws each, and reports for each end the mean over seeds and the standard deviation s over seeds. An end agrees if |mean − printed| ≤ max(0.55 u, 4 s). Rationale: the paper does not state B; 4 s at B = 1,000 covers a printed end that came from one run with B ≥ 500 at about the 2σ level or better, and the paper's own statement that redrawing moves its interval ends "by up to .7" (Table S7) is of this size. If a replicator gives no s, the fallback tolerance is max(0.55 u, 5% of the printed interval width).
3. **Exact intervals** (the paper's "exact, from all possible draws", sets with ten places or fewer): no redraw noise; an end agrees if it is within 0.55 u under the primary reading or under any of the standard percentile definitions `linear`, `lower`, `higher`, `nearest`, `midpoint` (the paper does not say which), and which one matched is recorded.
4. **A row agrees** only if its point and both interval ends agree. It **differs** if any recomputed part is outside its tolerance; both values are then shown. It **cannot be recomputed** if the quantity cannot be computed from stored raw files (the reason is given). If the point is recomputed but the interval is not, the row is classed by the point and marked "partial".
5. **Readings.** Where the paper's method is ambiguous, the replicator states its primary reading (the most literal reading of the paper's text, chosen before comparing) and may give alternatives. Only the primary reading decides the class; alternatives are reported as findings, and as possible causes of a difference.
6. **Repeated values** (`dup_of`) are compared with the recomputation of the row they repeat unless they were recomputed themselves.

## Blindness
Replicators work from the paper's stated method and raw stored files only: per-photo, per-place, per-pair or per-answer records (`results/dimed_errors/errors_44runs.npz`, `experiments/R2/gate1_records/*.jsonl.gz`, `results/x22/records.jsonl.gz`, `experiments/X6_claim1/odds_exposed_errors.json.gz`, and other raw records that the method names). They must not read `reports/NUMBERS.md`, `code/paper_numbers*.py`, any `*.out.txt`, any code of the repository, or any RESULT, RULING, judge, verdict, summary or gate file that states final numbers. Each replicator logs every file it opened; a separate agent audits these logs.

## Positive control
Before the comparison is read, a separate agent plants 3 deliberately altered values into a copy of `LIST.json` and seals the key. The compare program (`tools/compare.py`, written before the recomputations) is run on the planted copy; it must flag all 3 planted rows as DIFFERS (3/3), or no verdict is read.


## Counts

1581 rows: R 728, C 540, A 37, M 132, L 66, T 78. In scope for recomputation (R, C, A): 1305. Of these, 237 repeat another row. 348 in-scope rows carry an interval.


| Group | Rows | What |
|---|---:|---|
| G01_table5 | 81 | Table 5 and its notes (published runs on seven benchmarks, cut photos) |
| G02_sec55_cut | 80 | Section 5.5 text on cut photos (counts of runs, the constant, leave-one-set-out), S5 DIODE places and one benchmark left out, S6 width sensitivity and 'not shown without DIODE' |
| G03_lines | 36 | Table 3 (size error by number of lines), pairs of models, S1 more on lines and common origin, section 3.2 encoder-family correlations |
| G04_table4 | 90 | Table 4: the two lines on ten exposed sets (line averages, c, c_place, truth scatter, against the better line) |
| G05_sec53_text | 56 | Section 5.3 text after Table 4 (KITTI 42%, truth scatter limits, leave-one-model-out c on RELLIS-3D/DDAD, true-camera counts, RMSE over ten sets, lead over the MoGe line) and the abstract's place-part statements |
| G06_sec51_table1 | 105 | Section 5.1 and Table 1 (fixed average of four vs MetricAnything on ZEDD/RELLIS-3D/FIORD), our controls, RELLIS drives, 5.5 'camera on our three later sets', S2 'the camera and averaging', section 6 FIORD four views |
| G07_network | 89 | Section 5.4 (the constant .0407, the trained size network), Tables S1, S2, S3 and the S3 bullets; Table 6 rows on the small and the larger size network |
| G08a_tableS7 | 71 | Table S7: Table 5 on cut (published) and whole photos, with and without DIODE, and whole minus cut |
| G08b_s8_whole_text | 102 | Section 5.5 'How the photos are fed' bullets, S8 'Five models on whole photos' text, set by set, what the averages hang on, place part on whole photos, averages of four and five, S2 whole-photo MoGe-2 errors |
| G09_s8_cuts | 107 | S8 Table S5 (turn and cut), parity of published runs, TUM-Ref, Table S6 and its text (the same 191 photos in two ways), shared error and averaging on the 191 photos; section 3.2 turn/cut figures; 5.1 turn/cut on the three later sets and TUM-Ref gains |
| G10_x17 | 43 | S8 'What does it': X17 feeding steps on 40 KITTI photos (MoGe-2 normal) |
| G11_cameras | 35 | S6 the camera of DIODE (pairs check, 1,336/1,321, 20.0 degrees) and S8 the camera of HAMMER (pairs check on HAMMER and ETH3D) |
| G12_s7_truth | 161 | S7 and Table S4: does the measured depth lie on the photos (readers' answers, planted faults); section 5.3 'A check made afterwards'; section 6 limit on measured depth |
| G13_test_not_run | 113 | Sections 4.1 and 5.2, Table 2 (laser misfits in Wanderland and TruckScenes), S4 departures and the odds |
| G14a_records | 95 | Section 5.6, Table 6 (our attempts) and Table 7 (three other sources of size), the counts of ideas and tests in section 1, S4 locked photos, S5 two further tries |
| G14b_misc | 41 | Arithmetic of section 3.3 (cut formula, worked example), data counts of 4.2, section 6 settings and re-runs, S1 small network with another encoder (.63), S2 upper bound on NYUv2 (.067/.056), S5 small gains need many places; and any other row not in a group above |

## Rows

Printed values as in the paper. "≥"/"≤": the paper states a bound; "~": the paper says about. The description is cut at 220 characters here; LIST.json has it in full, with the classifier's note.


### Not in scope (kinds M, L, T) (276 rows)

| id | kind | printed | dup of | description |
|---|---|---|---|---|
| L16.3 | T | 0 |  | rror than MoGe-2 with an interval above 0. Two still do if MoGe-2 gets one constant fitted elsewhere, none when both get |
| L16.15 | T | 1 |  | ropped or not (place part .46 to .78, 1 = full agreement), not clearly on two. [E] Wrong measured depth can look the sam |
| L24.1 | T | 1 |  | ## 1. Introduction |
| L26.1 | L | 12 |  | too far by one factor. In a study of 12 models on seven benchmarks, 79.3% of the failures it examined, pooled over 20 ru |
| L26.2 | L | 79.3 |  |  of 12 models on seven benchmarks, 79.3% of the failures it examined, pooled over 20 runs, 12 with and 8 without the tru |
| L26.3 | L | 20 |  | he failures it examined, pooled over 20 runs, 12 with and 8 without the true camera, were of this kind [1]; without DIOD |
| L26.4 | L | 12 |  | res it examined, pooled over 20 runs, 12 with and 8 without the true camera, were of this kind [1]; without DIODE, a set |
| L26.5 | L | 8 |  | ned, pooled over 20 runs, 12 with and 8 without the true camera, were of this kind [1]; without DIODE, a set whose depth |
| L26.6 | L | 80.3 |  |  is in question (section 6), it is 80.3%. (A failure is a photo with fewer than half of its pixels within a factor of 1. |
| L26.7 | M | 1.25 |  | f of its pixels within a factor of 1.25 of the truth. It is of this kind if one factor for the whole photo brings at lea |
| L26.8 | M | 90 |  |  for the whole photo brings at least 90% of its pixels within that range.)                                         Geome |
| L28.w1 | L | 2 |  |  |
| L30.w1 | L | 8 |  |  |
| L38.1 | T | 1 |  | 1. Two controls for a claimed gain in size: the older model plus one constant tha |
| L38.3 | T | 0, |  | e beat MoGe-2 with an interval above 0, two still do beside the constant, and none does with the true camera (section 5. |
| L39.1 | T | 2 |  | 2. A check on data that were new to us: a plain average of four public models has |
| L40.1 | T | 3 |  | 3. For two lines of models, how far their size errors agree from place to place o |
| L42.1 | T | 4 |  | 4. An observation on the published laser points of two data sets, seen in four sc |
| L45.1 | T | 2 |  | e not known to have seen, therefore stays open. Section 5.3 has only a hint, from the three data sets of contribution 2. |
| L53.1 | T | 2 |  | ## 2. Related work |
| L55.1 | L | 6 |  | tructure. With known camera, at least 6 of their 12 models fail on 7.8% of the photos (data sets counted equally); witho |
| L55.2 | L | 12 |  | th known camera, at least 6 of their 12 models fail on 7.8% of the photos (data sets counted equally); without DIODE (se |
| L55.3 | L | 7.8 |  |  least 6 of their 12 models fail on 7.8% of the photos (data sets counted equally); without DIODE (section 6) this is 5. |
| L55.4 | L | 5.3 |  | ; without DIODE (section 6) this is 5.3%, by their Table 5. Merged into six model families, shared failures (at least fo |
| L55.5 | L | 6.4 |  |  least four families) still hold for 6.4%, and without DIODE for about 5%, by their Appendix G. Of the 408 photos behind |
| L55.6 | L | 5 |  | for 6.4%, and without DIODE for about 5%, by their Appendix G. Of the 408 photos behind the 7.8%, 394 come from HAMMER a |
| L55.7 | L | 408 |  | out 5%, by their Appendix G. Of the 408 photos behind the 7.8%, 394 come from HAMMER and DIODE (173 of them from DIODE), |
| L55.8 | L | 7.8 | L55.3 | dix G. Of the 408 photos behind the 7.8%, 394 come from HAMMER and DIODE (173 of them from DIODE), where 99.5% and 82% o |
| L55.9 | L | 394 |  | . Of the 408 photos behind the 7.8%, 394 come from HAMMER and DIODE (173 of them from DIODE), where 99.5% and 82% of the |
| L55.10 | L | 173 |  | 8%, 394 come from HAMMER and DIODE (173 of them from DIODE), where 99.5% and 82% of the failing models err in the same d |
| L55.11 | L | 99.5 |  | DE (173 of them from DIODE), where 99.5% and 82% of the failing models err in the same direction. The 82% is DIODE alone |
| L55.12 | L | 82 |  | of them from DIODE), where 99.5% and 82% of the failing models err in the same direction. The 82% is DIODE alone, with t |
| L55.13 | L | 82 | L55.12 | odels err in the same direction. The 82% is DIODE alone, with the true camera; most likely [1] used the focal length tha |
| L55.14 | L | 84 |  |  zigzag board, the sequence explains 84% of the variation in signed size error, the model 7% and the interaction 10% (ro |
| L55.15 | L | 7 |  |  the sequence explains 84% of the variation in signed size error, the model 7% and the interaction 10% (rounded in [1]). |
| L55.16 | L | 10 |  |  the sequence explains 84% of the variation in signed size error, the model 7% and the interaction 10% (rounded in [1]). |
| L55.w1 | L | 6 |  |  |
| L55.w2 | L | 4 |  |  |
| L55.w3 | L | 3 |  |  |
| L55.w4 | L | 4 |  |  |
| L55.w5 | L | 8 | L30.w1 |  |
| L57.1 | L | 20 |  |  depth by the true one removed about 20% of the error. Kubota and Fukiage [23] compared the depth errors of 69 models af |
| L57.2 | L | 69 |  | age [23] compared the depth errors of 69 models after aligning scale and shift: models group partly by training set, and |
| L57.3 | L | 17 |  | nguage models tend to err alike [25], 17 vision-language models vote like about three [4], and many climate models count |
| L57.4 | L | .77 |  | rrors of two networks correlated at .77 or more; a network that reads the video directly erred differently (about .3 wit |
| L57.5 | L | .3 |  | eo directly erred differently (about .3 with 16 frames, .54 with 2), and a weighted average with it was better than eith |
| L57.6 | L | 16 |  | ctly erred differently (about .3 with 16 frames, .54 with 2), and a weighted average with it was better than either [3]. |
| L57.7 | L | .54 |  | fferently (about .3 with 16 frames, .54 with 2), and a weighted average with it was better than either [3]. That average |
| L57.8 | L | 2 |  | tly (about .3 with 16 frames, .54 with 2), and a weighted average with it was better than either [3]. That averages keep |
| L57.w1 | L | 3 |  |  |
| L59.w1 | M | 0.5 |  |  |
| L59.w2 | M | 0.33 |  |  |
| L61.1 | L | 1.25 |  | share of pixels within a factor of 1.25 from 62.6 to 48.7%; with a mixed bank of references it changed little (63.5%) [2 |
| L61.2 | L | 62.6 |  | ixels within a factor of 1.25 from 62.6 to 48.7%; with a mixed bank of references it changed little (63.5%) [20]. This i |
| L61.3 | L | 48.7 |  | thin a factor of 1.25 from 62.6 to 48.7%; with a mixed bank of references it changed little (63.5%) [20]. This is a base |
| L61.4 | L | 63.5 |  | .6 to 48.7%; with a mixed bank of references it changed little (63.5%) [20]. This is a baseline in [20], not its method. |
| L63.w1 | L | 6 |  |  |
| L63.w2 | L | 0.17 |  |  |
| L67.1 | T | 3 |  | ## 3. Measuring size error |
| L69.1 | T | 3.1 |  | ### 3.1 The error of one photo |
| L75.1 | M | −.10 |  | Given input of a worked example: a size error e = -0.10, where e is the median over pixels of ln(predicted depth / true depth). It is not a claim by itself; it is the input for L75.2. |
| L75.3 | M | 1,321 |  | st likely those of [1], used 1,321 pixels. This fits the photos to about 1%; the value in the camera file does not (S6). |
| L77.1 | M | 8 |  | n is published we use blocks of time: 8 photo numbers on NYUv2, 80 frame numbers on DDAD, never checked against the real |
| L77.2 | M | 80 |  | s of time: 8 photo numbers on NYUv2, 80 frame numbers on DDAD, never checked against the real rooms and drives. On DIODE |
| L79.1 | M | 95 |  | ; exceptions are named. Brackets are 95% intervals from redrawing whole places; in a few comparisons, listed in S5, ever |
| L81.1 | T | 3.2 |  | ### 3.2 Models and lines |
| L93.11 | T | 0, |  | interval of each of these differences includes 0, so this settles nothing; without DIODE (section 6) it is the same. [E] |
| L95.w1 | L | 4 |  |  |
| L95.w2 | L | 8 |  |  |
| L101.1 | T | 3.3 |  | ### 3.3 How much two lines share |
| L105.1 | T | 2 |  | > c = 2 · mean(a·b) / ( mean(a²) + mean(b²) ), |
| L107.1 | T | 1 |  | with means over places. c is 1 only when the errors are equal, and 0 when they are unrelated and at least one l |
| L107.2 | T | 0 |  | 1 only when the errors are equal, and 0 when they are unrelated and at least one line is right on average. A common offs |
| L107.3 | T | 0, |  | , opposite offsets can push it below 0, and lines of unequal accuracy cannot reach 1. Let R = √((mean(a²) + mean(b²))/2) |
| L107.4 | T | 1 |  | lines of unequal accuracy cannot reach 1. Let R = √((mean(a²) + mean(b²))/2) be the **pooled error** of the two lines. T |
| L107.5 | T | 2 |  | each 1. Let R = √((mean(a²) + mean(b²))/2) be the **pooled error** of the two lines. The root mean square error of their |
| L109.1 | T | 1 |  | > cut = 1 − √( (1 + c) / 2 ). |
| L109.2 | T | 1 |  | > cut = 1 − √( (1 + c) / 2 ). |
| L109.3 | T | 2 |  | > cut = 1 − √( (1 + c) / 2 ). |
| L113.1 | M | .10 |  | Given input of the worked example in 3.3: error of line a at place 1 = .10 (ln units). Not a claim by itself; it enters L113.7 to L113.15. |
| L113.2 | M | −.05 |  | Given input of the worked example: error of line a at place 2 = -.05. |
| L113.3 | M | .20 |  | Given input of the worked example: error of line a at place 3 = .20. |
| L113.4 | M | .08 |  | Given input of the worked example: error of line b at place 1 = .08. |
| L113.5 | M | .02 |  | Given input of the worked example: error of line b at place 2 = .02. |
| L113.6 | M | .15 |  | Given input of the worked example: error of line b at place 3 = .15. |
| L117.1 | T | 3.4 |  | ### 3.4 The ruler has errors too |
| L121.1 | T | 1 |  | > c = 1 − mean(D²) / (2V). |
| L121.2 | T | 2 |  | > c = 1 − mean(D²) / (2V). |
| L123.1 | T | 1 |  | quared error, and take the result from 1. A wrong truth moves both lines by the same amount, so it leaves the gap D as i |
| L129.1 | T | 4 |  | ## 4. Data, and the test we planned |
| L131.1 | T | 4.1 |  | ### 4.1 The test we planned |
| L133.3 | M | 65 |  | The photos were to be cut to a width of 65 degrees with their true camera, which the models are not told. |
| L135.1 | M | 95 |  | th sets. It needed, on both, a lower 95% bound of at least .15 for the rank correlation and, after correction for errors |
| L135.2 | M | .15 |  | both, a lower 95% bound of at least .15 for the rank correlation and, after correction for errors of the measured depth, |
| L135.3 | M | .25 |  | per bound of c or c_place fell below .25, and as not shown otherwise. All errors of the measured depth together were all |
| L135.4 | M | .025 |  | _place fell below .25, and as not shown otherwise. All errors of the measured depth together were allowed to reach .025. |
| L139.1 | T | 4.2 |  | ### 4.2 Photos used before |
| L143.w1 | L | 4 |  |  |
| L148.1 | T | 5 |  | ## 5. Results |
| L150.1 | T | 5.1 |  | ### 5.1 An average of four models on photos new to us |
| L152.w1 | M | 8 |  |  |
| L167.1 | M | 8 |  | The rule asked for at least 8%, an interval above 0 and no set more than 5% worse, and it was met. [F] |
| L167.2 | T | 0 |  | ed for at least 8%, an interval above 0 and no set more than 5% worse, and it was met. [F]        In side analyses fixed |
| L167.3 | M | 5 |  | interval above 0 and no set more than 5% worse, and it was met. [F]        In side analyses fixed in advance, the gain r |
| L173.6 | T | 0 |  | ]. The gain of Table 1 over all three sets keeps an interval above 0 if whole drives are redrawn: 16.5% [4.2, 28.4]. [P] |
| L176.1 | T | 5.2 |  | ### 5.2 The test we did not run |
| L185.w6 | M | 2 |  |  |
| L189.1 | M | 10 |  | the pull on a model that scatters by 10% inside a photo. On foot a second range comes from the program that our plan nam |
| L194.12 | M | 10 | L189.1 | Table 2 MAN TruckScenes, 3 scenes / What it does to the published depth |
| L202.1 | M | .025 | L135.4 | ther, and because our plan allowed .025 for all ruler errors together. Whoever uses these sets to judge depth from singl |
| L208.1 | T | 5.3 |  | ### 5.3 How much two lines share on photos used before |
| L216.1 | T | 1 |  | Table 3 1 / Lines |
| L217.1 | T | 2 |  | Table 3 2 / Lines |
| L218.1 | T | 3 |  | Table 3 3 / Lines |
| L219.1 | T | 4 |  | Table 3 4 / Lines |
| L229.w2 | M | 10 |  |  |
| L245.2 | T | 0, |  | e interval of the place part includes 0, and on HAMMER [E] it starts at .04. On whole photos, without the cut, the place |
| L251.1 | T | 0, |  | place part whose interval lies above 0, and there the doubt counts. On DDAD and NYUv2 a scatter of only .034 [.022, .043 |
| L251.20 | L | 2 |  | makers of KITTI give an accuracy of 2 cm for its laser [38]; for that of DDAD only a precision under 1 cm is given, that |
| L251.21 | L | 1 |  | that of DDAD only a precision under 1 cm is given, that is its spread and not an offset [41]. One Kinect, the type of se |
| L251.22 | L | 1.5 |  | h other, far against near, by about 1.5 to 3% (read by us from the colours of a figure) [57]. But such figures do not co |
| L251.23 | L | 3 |  | er, far against near, by about 1.5 to 3% (read by us from the colours of a figure) [57]. But such figures do not cover t |
| L251.24 | L | .12 |  | en its cameras were inconsistent by .12 to .49 degrees in five drives of one day [59], and authors from the group that m |
| L251.25 | L | .49 |  |  were inconsistent by .12 to .49 degrees in five drives of one day [59], and authors from the group that made DDAD suspe |
| L251.w5 | L | 3 |  |  |
| L251.w7 | L | 2 |  |  |
| L251.w8 | L | 5 |  |  |
| L253.w3 | M | 2 |  |  |
| L253.w5 | M | 4 |  |  |
| L255.9 | T | 0 |  |  each of these five intervals includes 0. On DDAD [E] c_place falls from .49 to .29 [−.07, .56] without UniDepthV2-L, so |
| L255.12 | T | 0 |  | era the interval of c_place lies above 0 on seven of the ten sets, not on ETH3D and FIORD, and on DIODE it lies below 0. |
| L255.13 | T | 0 |  |  and FIORD, and on DIODE it lies below 0. But the averages of the lines then differ more on some sets: c itself is clear |
| L255.14 | T | 0 |  | n some sets: c itself is clearly above 0 on only four (iBims-1, HAMMER, ZEDD, RELLIS-3D); on whole photos it is on KITTI |
| L257.5 | T | 0 |  | d over it, 9.8% [2.0, 18.9], includes 0 if KITTI, ZEDD or iBims-1 is left out. The average beat the better line of a set |
| L259.1 | T | 5.4 |  | ### 5.4 On seven benchmarks, one constant is a strong opponent |
| L263.2 | L | 14.70 |  | he mean relative depth error from 14.70% (MoGe-3) to 12.64%.                                     It met two of its three |
| L263.3 | L | 12.64 |  | pth error from 14.70% (MoGe-3) to 12.64%.                                     It met two of its three conditions: it was |
| L263.5 | M | 6 | L473.4 | han MoGe-2 at held-out places of 5 of 6 training families, and it had 11.1% [7.3, 14.9] less size error on the seven ben |
| L263.w2 | M | 3 |  |  |
| L269.1 | T | 5.5 |  | ### 5.5 Two controls for a gain in size |
| L285.1 | T | 0 |  | s; for UniK3D-L the lower end lies at 0 within the noise of the draws. Left out of 18 published runs: four large ones (a |
| L285.3 | T | 0 |  | er than MoGe-2 with an interval above 0 in any column, and eight smaller sizes, all worse than MoGe-2 without the camera |
| L287.1 | T | 0 |  | the first two columns no longer exclude 0. Over MoGe-2, UniK3D-L has 11.5 [−.3, 22.0], Depth Pro 2 L 8.0 [−.4, 15.3] and |
| L291.2 | T | 0, |  |  plain MoGe-2 with an interval above 0, and two of them, MetricAnything and the largest Depth Pro 2, still beat MoGe-2 p |
| L292.2 | T | 0, |  |  beats MoGe-2 with an interval above 0, with or without DIODE (cut photos; whole ones below).        Four of the five le |
| L294.1 | T | 0 |  | on seven with an interval that excludes 0; without DIODE on all nine, on six with such an interval. This fits [1], where |
| L297.n0 | T |  |  |  |
| L298.7 | T | 0 |  | , but only just: the lower end lies at 0 (9.5% [−.0, 18.1]) and was above it in 18 of 20 repeats of the draws. No change |
| L298.10 | M | 20 |  | .0, 18.1]) and was above it in 18 of 20 repeats of the draws. No change is shown (−2.3 points [−5.0, .2]). That these tw |
| L306.1 | T | 5.6 |  | ### 5.6 What we tried for better size, and what became of it |
| L313.1 | M | 15 |  | Table 6 Labels from many views of one scene / Result |
| L316.w2 | M | 3 |  |  |
| L319.2 | M | 60 |  | Table 6 Pasting a tile from another photo that agrees at its border and differs inside / Result |
| L323.8 | M | 80 |  | ng the count of rejections stand was 80%. And 17 of these 31 tried a weaker stand-in for the idea, such as frozen featur |
| L329.1 | M | 1.5 |  | ze. Each had to have errors at most 1.5 times as spread out as those of the four-model average, a correlation with its e |
| L329.2 | M | .3 |  | model average, a correlation with its errors of at most .3, and an answer for enough photos (50%, for real objects 30%). |
| L329.3 | M | 50 |  | model average, a correlation with its errors of at most .3, and an answer for enough photos (50%, for real objects 30%). |
| L329.4 | M | 30 |  | model average, a correlation with its errors of at most .3, and an answer for enough photos (50%, for real objects 30%). |
| L347.1 | T | 6 |  | ## 6. Limits |
| L351.1 | L | 887 | L532.1 |  file gives a focal length of 887 pixels; its photos, as the MoGe benchmark holds them, give about 1,336 in width and 1, |
| L351.4 | M | 1,321 | L75.3 | nd most likely those of [1], used 1,321 for both. The missing 1% in width changes no verdict on the 18 runs or on the co |
| L354.1 | M | 380 |  | r small photos. At a width of 380 pixels the makers' defaults gave nearer depths than ours on 32 exposed photos, on aver |
| L354.5 | M | 816 |  |  (UniDepthV2) in ln depth; at 816 pixels the averages differ by at most .012, at 1516 pixels not at all. We have no inte |
| L354.7 | M | 1516 |  | s differ by at most .012, at 1516 pixels not at all. We have no intervals for these averages. [E] For the published erro |
| L357.w2 | M | 3 |  |  |
| L365.1 | T | 7 |  | ## 7. Conclusion |
| L374.2 | T | 0, |  | r than MoGe-2 with an interval above 0, two still did against MoGe-2 plus the constant, and none did with the true camer |
| L457.2 | M | .50 |  | alf of the error (lower end at least .50) or at most .625 of it (upper end). It showed neither, so this is no finding. F |
| L457.3 | M | .625 |  | lower end at least .50) or at most .625 of it (upper end). It showed neither, so this is no finding. Faults of the depth |
| L463.w2 | L | 4 |  |  |
| L473.1 | M | 5 |  | Table S1 Better than MoGe-2 at held-out places of at least 5 of 6 training families / Condition, all three needed |
| L473.2 | M | 6 |  | Table S1 Better than MoGe-2 at held-out places of at least 5 of 6 training families / Condition, all three needed |
| L474.1 | M | 8 |  | Table S1 At least 8% less size error on the seven benchmarks, interval above 0 / Condition, all three needed |
| L474.2 | T | 0 |  | Table S1 At least 8% less size error on the seven benchmarks, interval above 0 / Condition, all three needed |
| L475.1 | T | 0, |  | Table S1 Better than MoGe-2 plus one constant, interval above 0, for two versions of the constant / Condition, all three needed |
| L478.6 | M | 6 |  |  Under an earlier version of the rule (6 of 7 families and 8% on the benchmarks) the network would have passed. Hypersim |
| L478.7 | M | 7 |  |  an earlier version of the rule (6 of 7 families and 8% on the benchmarks) the network would have passed. Hypersim got 4 |
| L478.8 | M | 8 | L474.1 | sion of the rule (6 of 7 families and 8% on the benchmarks) the network would have passed. Hypersim got 41.9% [18.2, 75. |
| L478.10 | T | 0 |  | for ARKitScenes the interval includes 0 (8.2% [−5.2, 19.3]). Two leaks are known: posters shared between homes in ARKitS |
| L478.14 | M | 30 |  |  held-out Argoverse 2 drives within 30 m of a training frame. Without them it is still 5 of 6, but ARKitScenes then gain |
| L499.1 | T | 1 |  | he one that MoGe-2 needed; a slope of 1 is right and 0 is useless. Inside a data set the slope is .48 at held-out places |
| L499.2 | T | 0 |  | e-2 needed; a slope of 1 is right and 0 is useless. Inside a data set the slope is .48 at held-out places of its own tra |
| L506.1 | M | 4 |  | work changed: the family bar went from 4 of 5 to 6 of 7 to 5 of 6, with one simulated family taken out of the count; the |
| L506.2 | M | 5 |  | hanged: the family bar went from 4 of 5 to 6 of 7 to 5 of 6, with one simulated family taken out of the count; the compa |
| L506.3 | M | 6 | L478.6 | d: the family bar went from 4 of 5 to 6 of 7 to 5 of 6, with one simulated family taken out of the count; the comparison |
| L506.4 | M | 7 | L478.7 | e family bar went from 4 of 5 to 6 of 7 to 5 of 6, with one simulated family taken out of the count; the comparison with |
| L506.5 | M | 5 | L473.1 | mily bar went from 4 of 5 to 6 of 7 to 5 of 6, with one simulated family taken out of the count; the comparison with one |
| L506.6 | M | 6, | L473.2 | r went from 4 of 5 to 6 of 7 to 5 of 6, with one simulated family taken out of the count; the comparison with one consta |
| L506.w2 | M | 3 |  |  |
| L507.1 | M | 8 | L167.1 | ur tests: for the four models and the 8% of Table 1, which were fixed after the seven benchmarks had been scored, for th |
| L508.w3 | M | 2 |  |  |
| L509.5 | M | .020 |  | with a bound on the ruler error of .020 (.13 and .68; at .025 it is .07 and .68). They describe our rule on old photos a |
| L509.8 | M | .025 | L135.4 | ler error of .020 (.13 and .68; at .025 it is .07 and .68). They describe our rule on old photos and are no forecast for |
| L524.1 | M | 5 |  | l gains need many places.** To find a 5% gain in about 80% of tests takes about 71 to 502 separate places if results var |
| L524.2 | M | 80 |  | places.** To find a 5% gain in about 80% of tests takes about 71 to 502 separate places if results vary moderately betwe |
| L526.1 | T | 4.0 |  | ghts of MoGe-2 are under CC BY-NC-SA 4.0, UniDepthV2 is under CC BY-NC 4.0, and UniK3D is under one of the two: its lice |
| L526.2 | T | 4.0 |  | SA 4.0, UniDepthV2 is under CC BY-NC 4.0, and UniK3D is under one of the two: its licence file and its readme differ. Mo |
| L528.1 | T | 1 |  | ay nothing about depth from photos.** (1) Training one small image classifier in groups of its parts, to save time, fail |
| L528.6 | M | .3 |  | ayers) held an accuracy within .3 points of ordinary training. Ordinary training itself held it in 14 of 50 runs, with a |
| L528.9 | T | 2 |  | 14 of 50 runs, with a smaller budget. (2) A test meant to tell missing from misread was not built, because on paper no o |
| L532.1 | L | 886.81 |  | DE gives a focal length of 886.81 pixels in width and 927.06 in height, for photos of 1,024 by 768 pixels. The one publi |
| L532.2 | L | 927.06 |  | gth of 886.81 pixels in width and 927.06 in height, for photos of 1,024 by 768 pixels. The one public check that we know |
| L532.3 | L | 1,024 |  | nd 927.06 in height, for photos of 1,024 by 768 pixels. The one public check that we know [40], a fit by hand that makes |
| L532.4 | L | 768 |  | eight, for photos of 1,024 by 768 pixels. The one public check that we know [40], a fit by hand that makes the walls squ |
| L532.5 | L | 1,321 |  |  a fit by hand that makes the walls square in a few depth maps, by an author of MoGe-2, our baseline, gives about 1,321. |
| L534.2 | M | 20 |  | formed all 675 pairs that are 20 degrees apart; 607 were usable, from all 20 scans in 6 scenes. The other 68, all indoor |
| L534.7 | M | 5 |  | air the best focal length lies within 5% of 1,321, in none within 5% of the camera file. The photos give about 1,336 pix |
| L534.8 | L | 1,321, | L532.5 | t focal length lies within 5% of 1,321, in none within 5% of the camera file. The photos give about 1,336 pixels in widt |
| L534.9 | M | 5 | L534.7 | es within 5% of 1,321, in none within 5% of the camera file. The photos give about 1,336 pixels in width and 1,321 in he |
| L536.1 | M | 1,321 | L75.3 | e runs of ours in this paper used 1,321 for both directions. Those of [1], which take their cameras from the MoGe benchm |
| L536.4 | M | 0 |  | ry model follow it by some share from 0 to 1, the same on all photos of DIODE (calculated). Then no verdict on the 18 ru |
| L536.5 | M | 1, |  | del follow it by some share from 0 to 1, the same on all photos of DIODE (calculated). Then no verdict on the 18 runs or |
| L536.w3 | M | 10 |  |  |
| L544.4 | M | 5.5 |  | of it alike or near things more, by 5.5 to 15.4 pixels (size 1) or by twice that. We planted no faults to the side, beca |
| L544.5 | M | 15.4 |  |  near things more, by 5.5 to 15.4 pixels (size 1) or by twice that. We planted no faults to the side, because they matte |
| L544.6 | T | 1 |  | hings more, by 5.5 to 15.4 pixels (size 1) or by twice that. We planted no faults to the side, because they matter less: |
| L544.7 | T | 1 |  | de, because they matter less: at size 1 they would give less than .07 of the place part on every set. Two readers judged |
| L544.9 | M | 2 |  | y beside the things by more than about 2 to 3.5 pixels in at least two places, to one side or all outward or inward from |
| L544.10 | M | 3.5 |  | hings by more than about 2 to 3.5 pixels in at least two places, to one side or all outward or inward from the middle of |
| L546.3 | T | 1 |  | s had found only 2 of 9 faults of size 1 on DDAD. On RELLIS-3D the agent who built the check had found none of 3 planted |
| L548.1 | T | 1 |  |  has four planted faults, two of size 1 and two of double size. Two readers make this eight readings, four for each size |
| L548.2 | M | 45 |  |  names the right side, within 45 degrees. "Fits" and "does not fit" both need proof from each reader: at least two of th |
| L548.3 | M | 3 |  | tures called wrong. "Fits" also needs 3 of the 4 readings at size 1 and 5 of all 8. No photo may be called wrong by both |
| L548.4 | M | 4 |  | led wrong. "Fits" also needs 3 of the 4 readings at size 1 and 5 of all 8. No photo may be called wrong by both readers. |
| L548.5 | T | 1 |  | lso needs 3 of the 4 readings at size 1 and 5 of all 8. No photo may be called wrong by both readers. At least 60% of th |
| L548.6 | M | 5 |  | eds 3 of the 4 readings at size 1 and 5 of all 8. No photo may be called wrong by both readers. At least 60% of the phot |
| L548.7 | M | 8 |  | f the 4 readings at size 1 and 5 of all 8. No photo may be called wrong by both readers. At least 60% of the photos must |
| L548.8 | M | 60 |  | lled wrong by both readers. At least 60% of the photos must be called right by both, or right by one and "cannot say" by |
| L550.2 | M | 640 |  | xels of the photos as we used them, 640 (NYUv2, iBims-1), 750 (KITTI) or 1,022 to 1,024 wide. Size 1 is given for faults |
| L550.3 | M | 750 |  |  we used them, 640 (NYUv2, iBims-1), 750 (KITTI) or 1,022 to 1,024 wide. Size 1 is given for faults that move all points |
| L550.4 | M | 1,022 |  |  (NYUv2, iBims-1), 750 (KITTI) or 1,022 to 1,024 wide. Size 1 is given for faults that move all points alike; where near |
| L550.5 | M | 1,024 |  | iBims-1), 750 (KITTI) or 1,022 to 1,024 wide. Size 1 is given for faults that move all points alike; where near things m |
| L550.6 | T | 1 |  |  (KITTI) or 1,022 to 1,024 wide. Size 1 is given for faults that move all points alike; where near things move more, the |
| L550.7 | M | 8.9 |  |  more, the nearest quarter moves by 8.9 (KITTI), 7.3 (DDAD) or 12.5 pixels (RELLIS-3D), on the other sets by the same nu |
| L550.8 | M | 7.3 |  | earest quarter moves by 8.9 (KITTI), 7.3 (DDAD) or 12.5 pixels (RELLIS-3D), on the other sets by the same number. Misfit |
| L550.9 | M | 12.5 |  | y 8.9 (KITTI), 7.3 (DDAD) or 12.5 pixels (RELLIS-3D), on the other sets by the same number. Misfit that matters: up or d |
| L550.10 | M | 24 |  | th scatter of Table 4; worked out on 24 other photos per set. On the sets marked † in Table 4 such an error can give onl |
| L554.8 | M | 9.6 |  | Table S4 NYUv2 / Size 1, pixels |
| L555.8 | M | 9.6 |  | Table S4 iBims-1 / Size 1, pixels |
| L556.8 | M | 15.4 |  | Table S4 DIODE / Size 1, pixels |
| L557.8 | M | 5.9 |  | Table S4 KITTI / Size 1, pixels |
| L558.8 | M | 5.5 |  | Table S4 DDAD / Size 1, pixels |
| L559.8 | M | 8.5 |  | Table S4 RELLIS-3D / Size 1, pixels |
| L560.8 | M | 15.4 |  | Table S4 ETH3D / Size 1, pixels |
| L561.8 | M | 15.3 |  | Table S4 HAMMER / Size 1, pixels |
| L562.8 | M | 15.4 |  | Table S4 ZEDD / Size 1, pixels |
| L563.8 | M | 15.4 |  | Table S4 FIORD / Size 1, pixels |
| L566.9 | M | .25 |  | are of .31 of the place part, where .25 is the border). On FIORD both did so in one of the four photos without a planted |
| L570.2 | M | 13 |  | got "fits" in only 54% of cases with 13 photos and 70% with 5. A set of 5 photos with a quarter of its places off by dou |
| L570.4 | M | 5 |  | % of cases with 13 photos and 70% with 5. A set of 5 photos with a quarter of its places off by double size still got it |
| L570.5 | M | 5 |  | th 13 photos and 70% with 5. A set of 5 photos with a quarter of its places off by double size still got it in 20%. So " |
| L572.12 | M | 4.8 |  | p by 4 pixels, just under the 4.8 pixels at which "fits" would have been taken away. On other photos of NYUv2 most of su |
| L587.1 | M | 70 |  |  photos of FIORD were views of 70 degrees that we had first cut from fisheye photos with their calibration. In our older |
| L587.4 | M | 2,048, |  |  the benchmark that we found are 2,048, 1,400 and 1,664, and the cut photos of our last run ("Five models on whole photo |
| L587.5 | M | 1,400 |  | enchmark that we found are 2,048, 1,400 and 1,664, and the cut photos of our last run ("Five models on whole photos") ha |
| L587.6 | M | 1,664, |  | that we found are 2,048, 1,400 and 1,664, and the cut photos of our last run ("Five models on whole photos") had these.* |
| L594.6 | M | 384 |  | ze of the input (shorter side 384 pixels, about half the image tokens inside MoGe-2), in the masks (each model's own) an |
| L600.1 | M | .0407 | L261.1 | Table S6 MoGe-2 plus the constant .0407 /  |
| L611.3 | M | 1,800 |  | ns, with and without the turn, at 1,800 and at 3,600 tokens; all measured points, drives counted equally). This is .87 [ |
| L611.4 | M | 3,600 |  | without the turn, at 1,800 and at 3,600 tokens; all measured points, drives counted equally). This is .87 [.75, 1.03] of |
| L611.9 | M | 3,600 | L611.4 | ps are smaller and partly cancel: 3,600 instead of 1,800 tokens give −.028 and −.012, the turn +.016 and −.002. The erro |
| L611.10 | M | 1,800 | L611.3 | d partly cancel: 3,600 instead of 1,800 tokens give −.028 and −.012, the turn +.016 and −.002. The error of all 40 photo |
| L613.1 | M | 3,600 | L611.4 | With the true camera, 3,600 tokens, no turn and the score of section 3.1, the constant helps on these whole |
| L613.15 | M | 8 |  | ln depth by +.179 [.162, .195] under 8 m and by −.009 [−.022, .004] beyond 30 m. The depth of the cut photos is not righ |
| L613.17 | M | 30 |  | m and by −.009 [−.022, .004] beyond 30 m. The depth of the cut photos is not right then either: points under 8 m come ou |
| L613.18 | M | 8 | L613.15 |  not right then either: points under 8 m come out too far (+.106), those beyond 30 m too near (−.118), and in the median |
| L613.20 | M | 30 | L613.17 | e out too far (+.106), those beyond 30 m too near (−.118), and in the median this cancels. The constant harms points nea |
| L615.1 | M | 60 |  |  photo (as wide, but only the middle 60% of the height) does not settle it. On the same points its error lies −.132 [−.1 |
| L621.1 | M | 20 |  | s were fed with cut photos.* On every 20th photo (179) we also ran the loader's cut photo. There our runs give the publi |
| L645.4 | T | 0 |  | re losses, with intervals that include 0. With unknown camera the equal averages of the constant, 7.9 and 7.8%, hide two |
| L647.10 | M | .0407 | L261.1 | .092). The harm does not come from .0407 having been fitted on cut photos: constants fitted on whole photos of the other |
| L647.16 | M | .02 |  | e of the constant: 1.7% [.3, 3.1] at .02 and 14.6% [10.4, 19.4] at .06. We say "fed" and not "cut" in this part, because |
| L647.18 | M | .06 |  | 3.1] at .02 and 14.6% [10.4, 19.4] at .06. We say "fed" and not "cut" in this part, because the number of pixels changes |
| L651.8 | M | 5 |  | e the focal length of the file within 5%. On HAMMER 342 of 1,463 pairs were usable, from all 7 scenes; the others had to |
| L651.13 | M | 5 |  | ned too little. 89% of them lie within 5% of the file, and in every scene the middle pair lies within 2%. So by our rule |
| L651.15 | M | 5 |  | al length in the file is right within 5%, and by the middle pairs within about 2%. This is far less than the shift, whic |

### G01_table5 (81 rows)

| id | kind | printed | dup of | description |
|---|---|---|---|---|
| L16.2 | C | 18 | L285.2 | Number of published runs of [1] compared against the published MoGe-2 run on the seven benchmarks (cut photos): the 6 model rows of Table 5 (largest Depth Pro 2, MetricAnything, UniK3D-L, FoundationGeo-1.1, Depth Pro 2 L… |
| L16.4 | R | 7.9 [5.4, 10.7] | L277.1 | Gain (%) of the published MoGe-2 run plus the constant .0407 over the plain published MoGe-2 run. Unknown camera, photos cut by the MoGe loader, seven benchmarks. Gain = 100*(1 - avg/e+.0407/ / avg/e/), with photos equal… |
| L16.6 | R | 15.3 [11.7, 19.7] | L277.2 | Increase (%) in the average /e/ of the published MoGe-2 run with the true camera when the constant .0407 is added to every photo's e, against plain MoGe-2 with the true camera. Cut photos, seven benchmarks, photos equal … |
| L38.2 | C | 18 | L285.2 | Number of published runs of [1] compared with the published MoGe-2 run (6 Table 5 rows + 4 large left out + 8 smaller sizes). Count. |
| L261.9 | R | 7.9 | L277.1 | Gain of MoGe-2 plus .0407 over plain MoGe-2, both from the PUBLISHED MoGe-2 run. Camera unknown, cut photos, seven benchmarks. Photos equal within place, places within set, sets equal. Positive = less error. Unit: %. |
| L277.1 | R | 7.9 [5.4, 10.7] |  | Gain of published MoGe-2 with the constant .0407 added to every ln predicted depth (so e becomes e + .0407 on every photo) over plain published MoGe-2, both with unknown camera. Protocol: seven benchmarks NYUv2, KITTI, E… |
| L277.2 | R | −15.3 [−19.7, −11.7] |  | Gain of published MoGe-2 + .0407 (added to every ln predicted depth) over plain published MoGe-2, both given the true focal length (DIODE: 1,321 px). The printed negative value means the constant raises the error by 15.3… |
| L277.3 | R | −17.2 [−23.0, −12.8] |  | Gain of published MoGe-2 + .0407 over plain published MoGe-2, both with the true focal length. Six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal over the six. Negative = the constant r… |
| L278.1 | R | 23.7 [17.2, 29.4] |  | Gain of the published run of the largest Depth Pro 2 (called 'H+' in [1]) over published MoGe-2, both with unknown camera. Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. Published per-photo… |
| L278.2 | R | 17.1 [8.8, 24.4] |  | Gain of the published largest Depth Pro 2 (unknown camera, no constant) over published MoGe-2 + .0407 (constant added to every ln predicted depth; unknown camera). Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1,… |
| L278.3 | R | 19.6 [10.5, 27.3] |  | Gain of the published largest Depth Pro 2 plus its own constant over published MoGe-2 plus its own constant, both with unknown camera. For each model and each benchmark, a constant is fitted on the other six benchmarks (… |
| L278.4 | R | 8.8 [−6.0, 21.0] |  | Gain of the published largest Depth Pro 2 over published MoGe-2, both given the true focal length (DIODE 1,321 px). Photos still cut by the MoGe loader. Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIOD… |
| L278.5 | R | 8.9 [−9.7, 23.4] |  | Gain of the published largest Depth Pro 2 over published MoGe-2, both with the true focal length. Six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal over the six. Published per-photo ru… |
| L279.1 | R | 20.6 [14.6, 26.8] |  | Gain of published MetricAnything over published MoGe-2, both with unknown camera. Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. Published per-photo runs of [1] on photos cut by the MoGe lo… |
| L279.2 | R | 13.8 [8.3, 19.2] |  | Gain of published MetricAnything (unknown camera, no constant) over published MoGe-2 + .0407 (unknown camera). Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. Published per-photo runs of [1]… |
| L279.3 | R | 17.5 [10.9, 24.1] |  | Gain of published MetricAnything plus its own constant over published MoGe-2 plus its own constant, both with unknown camera. Each model's constant for a benchmark is fitted on the other six benchmarks and added to ln pr… |
| L279.4 | R | −12.0 [−19.7, −6.0] |  | Gain of published MetricAnything over published MoGe-2, both with the true focal length (DIODE 1,321 px), photos cut by the MoGe loader. Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. Publi… |
| L279.5 | R | −15.6 [−26.0, −7.4] |  | Gain of published MetricAnything over published MoGe-2, both with the true focal length. Six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal. Published per-photo runs of [1] on loader-cu… |
| L280.1 | R | 11.9 [2.4, 21.1] |  | Gain of published UniK3D-L over published MoGe-2, both with unknown camera. Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. Published per-photo runs of [1] on photos cut by the MoGe loader w… |
| L280.2 | R | 4.3 [−5.8, 13.6] |  | Gain of published UniK3D-L (unknown camera, no constant) over published MoGe-2 + .0407 (unknown camera). Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. Published per-photo runs of [1] on lo… |
| L280.3 | R | 10.2 [.1, 19.0] |  | Gain of published UniK3D-L plus its own constant over published MoGe-2 plus its own constant, both with unknown camera. Each model's constant for a benchmark is fitted on the other six benchmarks and added to ln predicte… |
| L280.4 | R | −2.4 [−18.6, 11.0] |  | Gain of published UniK3D-L over published MoGe-2, both with the true camera (focal length added; DIODE 1,321 px), photos cut by the MoGe loader. Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMME… |
| L280.5 | R | −5.3 [−27.2, 11.3] |  | Gain of published UniK3D-L over published MoGe-2, both with the true camera. Six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal. Published per-photo runs of [1] on loader-cut photos. Pe… |
| L281.1 | R | 11.3 [1.1, 20.2] |  | Gain of published FoundationGeo-1.1 over published MoGe-2, both with unknown camera. Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. Published per-photo runs of [1] on photos cut by the MoGe… |
| L281.2 | R | 3.7 [−8.5, 13.7] |  | Gain of published FoundationGeo-1.1 (unknown camera, no constant) over published MoGe-2 + .0407 (unknown camera). Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. Published per-photo runs of … |
| L281.3 | R | 5.8 [−6.3, 15.8] |  | Gain of published FoundationGeo-1.1 plus its own constant over published MoGe-2 plus its own constant, both with unknown camera. Each constant is fitted, per held-out benchmark, on the other six benchmarks and added to l… |
| L281.4 | R | −15.0 [−31.8, −1.7] |  | Gain of published FoundationGeo-1.1 over published MoGe-2, both with the true focal length (DIODE 1,321 px), photos cut by the MoGe loader. Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. Pu… |
| L281.5 | R | −18.3 [−39.4, −2.9] |  | Gain of published FoundationGeo-1.1 over published MoGe-2, both with the true focal length. Six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal. Published per-photo runs of [1] on loader… |
| L282.1 | R | 9.1 [1.9, 15.5] |  | Gain of the published Depth Pro 2 L run over published MoGe-2, both with unknown camera. Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. Published per-photo runs of [1] on photos cut by the … |
| L282.2 | R | 1.3 [−7.1, 8.4] |  | Gain of published Depth Pro 2 L (unknown camera, no constant) over published MoGe-2 + .0407 (unknown camera). Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. Published per-photo runs of [1] … |
| L282.3 | R | 4.4 [−4.4, 11.7] |  | Gain of published Depth Pro 2 L plus its own constant over published MoGe-2 plus its own constant, both with unknown camera. Each constant is fitted, per held-out benchmark, on the other six benchmarks and added to ln pr… |
| L282.4 | R | −4.3 [−16.8, 5.2] |  | Gain of published Depth Pro 2 L over published MoGe-2, both with the true focal length (DIODE 1,321 px), photos cut by the MoGe loader. Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. Publis… |
| L282.5 | R | −6.6 [−22.2, 4.5] |  | Gain of published Depth Pro 2 L over published MoGe-2, both with the true focal length. Six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal. Published per-photo runs of [1] on loader-cut… |
| L283.1 | R | −11.9 [−23.9, −.4] |  | Gain of published UniDepthV2-L over published MoGe-2, both with unknown camera (negative = more error than MoGe-2). Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. Published per-photo runs o… |
| L283.2 | R | −21.5 [−34.6, −9.5] |  | Gain of published UniDepthV2-L (unknown camera, no constant) over published MoGe-2 + .0407 (unknown camera). Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. Published per-photo runs of [1] o… |
| L283.3 | R | −19.9 [−33.6, −8.3] |  | Gain of published UniDepthV2-L plus its own constant over published MoGe-2 plus its own constant, both with unknown camera. Each constant is fitted, per held-out benchmark, on the other six benchmarks and added to ln pre… |
| L283.4 | R | −33.9 [−54.0, −17.6] |  | Gain of published UniDepthV2-L over published MoGe-2, both with the true camera (focal length added; DIODE 1,321 px), photos cut by the MoGe loader. Protocol: seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, H… |
| L283.5 | R | −24.6 [−45.1, −9.5] |  | Gain of published UniDepthV2-L over published MoGe-2, both with the true camera. Six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal. Published per-photo runs of [1] on loader-cut photos… |
| L285.2 | C | 18 |  | Number of published runs of [1] on the seven benchmarks (loader-cut photos) that section 5.5 compares with the reference published MoGe-2 run, the reference not counted: 6 shown as model rows in Table 5, plus 4 large run… |
| L285.5 | R | .141 |  | Size error E of the published MoGe-2 run of [1] (mean /e>, e = median ln(pred/true) per photo) on the seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER, unknown camera, loader-cut photos. Photos equal wi… |
| L285.7 | R | 7.9 | L277.1 | Gain of the published MoGe-2 run of [1] plus .0407 over plain published MoGe-2, unknown camera, loader-cut photos, seven benchmarks, Table 5 weighting. Unit: %. |
| L285.w1 | C | 4 |  | Number of the 18 published runs of [1] that are large models left out of Table 5: another MoGe-2, two sizes of MoGe-3 and Depth Pro. Unit: count. |
| L285.w2 | C | 2 |  | Number of MoGe-3 sizes among the published runs of [1] left out of Table 5. Unit: count. |
| L285.w3 | R | 0 |  | Number of the four left-out large published runs (another MoGe-2, two MoGe-3 sizes, Depth Pro) whose gain interval lies wholly above 0 in any of the five Table 5 columns. The columns are: unknown camera over published Mo… |
| L285.w4 | C | 8 |  | Number of smaller-size published runs of [1] left out of Table 5. Unit: count. |
| L285.w5 | R | 8 |  | Number of the eight left-out smaller-size published runs that are worse than published MoGe-2 with unknown camera, i.e. have a negative gain in Table 5 column 1. Protocol: seven benchmarks, loader-cut photos, photos equa… |
| L287.2 | R | 11.5 [−.3, 22.0] |  | Gain of published UniK3D-L over published MoGe-2, both with unknown camera, on six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal. Published per-photo runs of [1] on loader-cut photos. … |
| L287.3 | R | 8.0 [−.4, 15.3] |  | Gain of published Depth Pro 2 L over published MoGe-2, both with unknown camera, on six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal. Published per-photo runs of [1] on loader-cut pho… |
| L287.4 | R | −1.9 [−14.2, 9.0] |  | Gain of published UniDepthV2-L over published MoGe-2, both with unknown camera, on six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal. Published per-photo runs of [1] on loader-cut phot… |
| L287.5 | R | −9.7 [−22.7, 1.3] |  | Gain of published UniDepthV2-L (unknown camera, no constant) over published MoGe-2 + .0407 (unknown camera), on six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal. Published per-photo r… |
| L287.6 | R | 16.0 [4.6, 25.8] |  | Gain of published FoundationGeo-1.1 over published MoGe-2, both with unknown camera, on six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal. Published per-photo runs of [1] on loader-cut… |
| L287.7 | R | 9.6 [−3.4, 20.2] |  | Gain of published FoundationGeo-1.1 (unknown camera, no constant) over published MoGe-2 + .0407 (unknown camera), on six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal. Published per-ph… |
| L287.8 | R | 16.5 [4.7, 26.0] |  | Gain of published UniK3D-L plus its own constant over published MoGe-2 plus its own constant, unknown camera, on six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal. For each model and h… |
| L287.9 | R | −3.5 [−16.6, 8.3] |  | Gain of published UniDepthV2-L plus its own constant over published MoGe-2 plus its own constant, unknown camera, on six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal. Constants are fi… |
| L287.10 | R | 23.0 [13.4, 31.0] |  | Gain of the published largest Depth Pro 2 plus its own constant over published MoGe-2 plus its own constant, unknown camera, on six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal. Const… |
| L287.11 | R | 20.2 [11.7, 28.8] |  | Gain of published MetricAnything plus its own constant over published MoGe-2 plus its own constant, unknown camera, on six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal. Constants are … |
| L287.12 | R | 11.6 [−2.0, 22.2] |  | Gain of published FoundationGeo-1.1 plus its own constant over published MoGe-2 plus its own constant, unknown camera, on six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal. Constants a… |
| L287.13 | R | 4.5 [−5.4, 13.2] |  | Gain of published Depth Pro 2 L plus its own constant over published MoGe-2 plus its own constant, unknown camera, on six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), sets equal. Constants are f… |
| L287.w1 | R | 4 |  | Number of intervals in columns 1 and 2 of Table 5 that exclude 0 on the seven benchmarks but include 0 when recomputed on six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; same protocol, published… |
| L291.1 | C | 18 | L285.2 | Number of published runs of [1] compared with MoGe-2 in section 5.5: Table 5's six runs, plus four large runs left out of the table (another MoGe-2, two sizes of MoGe-3, Depth Pro), plus eight smaller sizes. MoGe-2 itsel… |
| L291.4 | R | 9 | L282.1 | Lower end of the range of the five unknown-camera gains over plain MoGe-2 (the five runs whose Table 5 column-1 interval lies above 0; published runs of [1], cut photos, seven benchmarks, places equal within set, sets eq… |
| L291.5 | R | 24 | L278.1 | Upper end of the same range: the maximum is the largest Depth Pro 2 at 23.7%, printed as 24%. |
| L291.6 | R | 1 | L282.2 | Lower end of the range of the same five runs' gains over MoGe-2 plus the constant .0407 (MoGe-2 ln depth + .0407; Table 5 column 2; unknown camera, cut photos, published runs, seven benchmarks, places then sets equal). T… |
| L291.7 | R | 17 | L278.2 | Upper end of the range in L291.6: the maximum is the largest Depth Pro 2 at 17.1%, printed as 17%. |
| L291.8 | R | 10.2 [.1, 19.0] | L280.3 | Gain (%) of UniK3D-L over MoGe-2 when each model (MoGe-2 included) has its own constant added to its ln depth on each benchmark. Each constant is fitted on the other six benchmarks (leave one benchmark out). Published ru… |
| L292.1 | C | 18 | L285.2 | Number of published runs compared in section 5.5: 18. |
| L292.6 | R | 8.8 [−6.0, 21.0] | L278.4 | Gain (%) of the largest Depth Pro 2 ('H+' in [1]) over MoGe-2, both given the true camera. Published runs, cut photos, seven benchmarks, places then sets equal. The interval redraws places. |
| L296.2 | C | 18 | L285.2 | Number of published runs in section 5.5: 18. |
| L297.2 | R | 15.3 | L277.2 | The same harm on photos cut by the loader (published runs, seven benchmarks), printed as a positive harm. It equals −(gain −15.3) in Table 5. |
| L351.6 | C | 18 | L285.2 | Number of published runs (per-photo results of [1]) compared with MoGe-2 in section 5.5 = 18. |
| L351.9 | C | 18 | L285.2 | Number of published runs compared with MoGe-2 = 18. |
| L353.1 | R | 15.3 | L277.2 | Harm of the constant .0407 (= -gain, %) for MoGe-2 plus the constant against plain MoGe-2. Both use the true camera; the published MoGe-2 run of [1] on photos cut by the MoGe loader; seven benchmarks; places equal within… |
| L374.1 | C | 18 | L285.2 | Number of published runs compared with MoGe-2 = 18. |
| L374.3 | R | 8.8 [−6.0, 21.0] | L278.4 | Gain (cut in average /e/, %, positive = less error) of the largest Depth Pro 2 ('H+' in [1]) over published MoGe-2. Both use the true camera; published runs of [1] on photos cut by the MoGe loader; seven benchmarks; plac… |
| L461.1 | R | .141 | L285.5 | Size error (mean /e/, ln units) of MoGe-2, published run of [1], unknown camera, photos cut by the MoGe loader, seven benchmarks. Photos equal within place, places within set, sets equal. |
| L514.1 | C | 18 | L285.2 | Number of published runs of [1] compared with MoGe-2 plus one constant. Count of runs. |
| L520.6 | C | 18 | L285.2 | Number of published runs of [1] considered in section 5.5. Count. |
| L536.6 | C | 18 | L285.2 | Count of published runs compared with MoGe-2 on the seven benchmarks (Table 5 and its note) = 18. |
| L645.5 | R | 7.9 | L277.1 | Gain, in %, of MoGe-2 plus .0407 over the published MoGe-2, unknown camera, cut photos (published errors of [1]), seven benchmarks. Places count equally within a set, sets equally. |
| L647.7 | R | .141 | L285.5 | Size error A of the published MoGe-2, unknown camera, cut photos, seven benchmarks, places counting equally within a set and sets equally. ln units. |
| L651.2 | C | 18 | L285.2 | Number of published runs compared with MoGe-2 in section 5.5. |

### G02_sec55_cut (80 rows)

| id | kind | printed | dup of | description |
|---|---|---|---|---|
| L16.1 | R | 5 | L291.w1 | Count of the 18 published runs of [1] (all models other than the published MoGe-2 run; seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; unknown camera; photos cut by the MoGe loader) whose gain over th… |
| L16.w1 | R | 2 | L291.w2 | Count of the same 18 published runs (seven benchmarks, unknown camera, cut photos, same weighting and place-redrawn 95% intervals) whose gain over the published MoGe-2 run plus the constant .0407 has lower end above 0. M… |
| L16.w2 | R | 0 | L292.w1 | Count of the 18 published runs whose gain over the published MoGe-2 run has a 95% interval above 0 when both get the true camera (true focal length given; photos cut by the MoGe loader; DIODE focal length 1,321 px; seven… |
| L38.w1 | R | 5 | L291.w1 | Same as L16.1: count of the 18 published runs whose gain over the published MoGe-2 run (unknown camera, cut photos, seven benchmarks, standard weighting) has a 95% place-redrawn interval above 0. |
| L38.w2 | R | 2 | L291.w2 | Same as L16.w1: count of the 18 runs whose gain over published MoGe-2 plus the constant .0407 has an interval above 0 (MetricAnything, largest Depth Pro 2). |
| L38.w3 | R | 0 | L292.w1 | Same as L16.w2: count of the 18 runs that beat the published MoGe-2 with an interval above 0 when both get the true camera (cut photos). |
| L38.w5 | R | 5 | L291.w1 | The five leading runs (restated as 'of the five'); same quantity as L16.1. |
| L77.4 | C | 6 | L291.3 | Number of distinct scenes from which DIODE's 20 scans (places) come. |
| L291.3 | C | 6 |  | Number of distinct scenes behind DIODE's 20 scans (the 20 scans are DIODE's places), counted from DIODE's scene labels: 6. |
| L291.w1 | R | 5 |  | Number of the 18 published runs (cut photos, unknown camera) whose gain over plain published MoGe-2 (seven benchmarks, places equal within set, sets equal) has a 95% place-redraw interval entirely above 0: 5 (largest Dep… |
| L291.w2 | R | 2 |  | Of those five runs, the number whose unknown-camera gain over MoGe-2 plus .0407 (cut photos, seven benchmarks) has an interval entirely above 0: 2 (MetricAnything, largest Depth Pro 2). |
| L291.w3 | R | 3 |  | The count in L291.w1 recomputed without DIODE (six benchmarks: NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; places then sets equal): 3. |
| L291.w4 | R | 4 |  | The count in L291.w1 recomputed with DIODE's places taken as its 6 scenes instead of its 20 scans (seven benchmarks, unknown camera, cut photos): 4. FoundationGeo-1.1 drops out. |
| L291.w5 | R | 2 |  | Number of the two runs (MetricAnything, largest Depth Pro 2) that still beat MoGe-2 plus .0407 with an interval above 0 in both variants, without DIODE and with DIODE scenes as places: 2. |
| L291.w6 | R | 2 |  | With an own constant for every model (Table 5 column 3; leave-one-benchmark-out constants, unknown camera, cut photos, seven benchmarks), the number of runs that lead MoGe-2 clearly (interval above 0): 2 (largest Depth P… |
| L292.3 | R | −.8 [−12.9, 9.6] |  | Gain (%) of UniK3D-L over plain MoGe-2 with unknown camera. Both are published runs of [1] on photos cut by the MoGe loader. Six benchmarks with KITTI left out: NYUv2, ETH3D, iBims-1, DDAD, DIODE, HAMMER. Photos equal wi… |
| L292.4 | R | −4.3 [−18.0, 7.1] |  | As L292.3 but for FoundationGeo-1.1: unknown camera, published runs, cut photos, six benchmarks without KITTI, gain over MoGe-2 in %. |
| L292.5 | R | −1.4 [−10.5, 6.3] |  | As L292.3 but for Depth Pro 2 L: unknown camera, published runs, cut photos, six benchmarks without KITTI, gain over MoGe-2 in %. |
| L292.7 | R | 16.4 [1.8, 28.5] |  | As L292.6 (largest Depth Pro 2 over MoGe-2, both true camera, published, cut) with KITTI left out. Six sets: NYUv2, ETH3D, iBims-1, DDAD, DIODE, HAMMER. |
| L292.8 | R | −5.9 [−15.2, 2.8] |  | As L292.6 with HAMMER left out. Six sets: NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE. |
| L292.9 | R | 18.7 [1.3, 32.4] |  | As L292.6 with both KITTI and DIODE left out. Five sets: NYUv2, ETH3D, iBims-1, DDAD, HAMMER. |
| L292.10 | R | −12.1 [−22.3, −2.7] |  | As L292.6 with both HAMMER and DIODE left out. Five sets: NYUv2, KITTI, ETH3D, iBims-1, DDAD. Negative = the largest Depth Pro 2 has more error. |
| L292.w1 | R | 0 |  | Number of the 18 published runs whose gain over MoGe-2, with both given the true focal length (published runs, cut photos, places then sets equal), has a 95% place-redraw interval entirely above 0, over the seven benchma… |
| L292.w2 | R | 4 |  | Of the five runs that lead with unknown camera (L291.w1), the number whose true-camera gain over MoGe-2 (both true camera, published, cut, seven benchmarks) has a point value below 0: 4 (MetricAnything −12.0, UniK3D-L −2… |
| L292.w3 | R | 3 |  | Of these four, the number whose unknown-camera gain over MoGe-2 (published, cut photos) no longer has an interval above 0 when KITTI is left out (six benchmarks): 3 (UniK3D-L, FoundationGeo-1.1, Depth Pro 2 L; MetricAnyt… |
| L294.2 | R | −8.2 [−15.4, −1.1] |  | Gain (%) of MoGe-2 plus .0407 over plain MoGe-2 on NYUv2 alone. Published MoGe-2 run of [1], photos cut by the MoGe loader, unknown camera. Photos equal within place (blocks of 8 photo numbers, 157 places), places equal.… |
| L294.3 | R | 11.4 [5.0, 17.2] |  | As L294.2 (MoGe-2+.0407 over MoGe-2, NYUv2 alone, unknown camera, places = blocks of 8 photo numbers) but on whole photos as the MoGe benchmark stores them (624×464), using our own MoGe-2 run (S8 'Five models on whole ph… |
| L294.4 | R | −10.8 [−13.9, −7.7] |  | Gain (%) of MoGe-2+.0407 over MoGe-2 on DDAD alone (50 places of 80 frame numbers), whole photos as stored, our own MoGe-2 run, unknown camera. Negative = the constant adds error. The interval redraws places. |
| L294.5 | R | −.7 |  | Gain (%) of MoGe-2+.0407 over MoGe-2 on DDAD alone, photos cut by the loader, published MoGe-2 run, unknown camera, places = blocks of 80 frame numbers. No interval is printed. |
| L294.6 | R | −6.7 [−22.0, 10.0] |  | Gain (%) of MoGe-2+.0407 over MoGe-2 on ETH3D alone (10 scenes as places), unknown camera. Most likely cut photos with the published MoGe-2 run: it is the published counterpart of the own-run −8.6 named in the next sente… |
| L294.w1 | R | 10 |  | Number of the ten exposed sets on which adding .0407 to MoGe-2's ln depth raises its per-set mean /e/ (gain point value < 0, places equal within set), with the true camera given and photos cut by the loader: 10. The ten … |
| L294.w2 | R | 7 |  | Of those ten sets, the number on which the 95% place-redraw interval of that per-set gain (MoGe-2+.0407 over MoGe-2, true camera, cut) lies entirely below 0: 7. |
| L294.w3 | R | 9 |  | L294.w1 counted over the nine sets without DIODE: 9 of 9. |
| L294.w4 | R | 6 |  | L294.w2 counted over the nine sets without DIODE: 6. |
| L296.w3 | R | 5 | L291.w1 | Back-reference to the count of five runs beating plain MoGe-2 (cut photos). |
| L296.w4 | R | 2 | L291.w2 | Back-reference to the count of two runs still beating MoGe-2 plus the constant (cut photos). |
| L296.w5 | R | 0 | L292.w1 | Back-reference to the count of none of the 18 beating MoGe-2 with the true camera (cut photos). |
| L351.7 | A | 3 |  | Lower end (3%) of the average relative difference on DIODE photos between depth along each pixel's ray and depth along the camera axis. It is the mean over pixels of sqrt(1 + ((u-cx)/fx)^2 + ((v-cy)/fy)^2) - 1, for 1,024… |
| L351.8 | A | 4 |  | Upper end (4%) of the average ray-vs-axis depth difference on DIODE photos (see L351.7). |
| L351.w1 | R | 0 |  | Number of verdicts that change when every model's DIODE predictions follow the 1.1 to 1.2% width-focal correction by a common share from 0 to 1 (calculated, not rerun) = no verdict (0). The verdicts are whether the gain … |
| L351.w2 | R | 0 |  | Without DIODE (six benchmarks; places equal within set, sets equal), with the true camera for both and photos cut by the MoGe loader: the number of the 18 published runs of [1] whose gain over published MoGe-2 (cut in av… |
| L374.w2 | R | 5 | L16.1 | Of the 18 published runs of [1] on the seven benchmarks (unknown camera, photos cut by the MoGe loader), the number whose gain over published MoGe-2 (cut in average /e/; places equal within set, sets equal) has a 95% int… |
| L374.w3 | R | 2 |  | Of the 18 published runs (unknown camera, cut photos, seven benchmarks), the number whose gain over MoGe-2 plus the constant .0407 has a 95% interval wholly above 0 = two (MetricAnything 13.8 [8.3, 19.2], largest Depth P… |
| L374.w4 | R | 0 |  | Of the 18 published runs, with the true camera for both and cut photos, on all seven benchmarks: the number whose gain over published MoGe-2 has a 95% interval wholly above 0 = none (0). |
| L374.w8 | R | 3 |  | Without DIODE (six benchmarks, sets equal), unknown camera, cut photos: the number of the 18 published runs whose gain over published MoGe-2 has a 95% interval wholly above 0 = three. UniK3D-L 11.5 [-.3, 22.0] is right o… |
| L374.w9 | R | 2 |  | Each model with its own constant fitted on the other six benchmarks (unknown camera, cut photos, seven benchmarks): the number of runs whose gain over MoGe-2 with its own constant is clearly above 0 = two (MetricAnything… |
| L520.2 | C | 6 | L291.3 | Number of distinct DIODE scenes from which the 20 scans come. Count. |
| L520.3 | R | 11.2 [−1.7, 22.1] |  | Gain (%) in mean /e/ of FoundationGeo-1.1 over MoGe-2, both published runs of [1]. Camera unknown, photos cut by the MoGe benchmark loader, seven benchmarks (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER). Photos cou… |
| L520.4 | R | −11.3 [−28.7, 3.6] |  | Gain (%) in mean /e/ of UniDepthV2-L over MoGe-2, both published runs of [1]. Camera unknown, cut photos, seven benchmarks. Photos equal within a place, places within a set, sets equal. DIODE's places are its 6 scenes in… |
| L520.5 | R | −10.3 [−21.3, .1] |  | Gain (%) in mean /e/ of the smaller MoGe-2 ViT-B (a published run of [1]) over the main published MoGe-2 run. Camera unknown, cut photos, seven benchmarks. Photos equal within a place, places within a set, sets equal. DI… |
| L520.w1 | R | 5 | L291.w1 | Number of the 18 published runs of [1] whose gain in mean /e/ over MoGe-2 (published run) has a 95% interval above 0. Camera unknown, cut photos, seven benchmarks, usual places (DIODE scans; NYUv2 8-photo blocks; DDAD 80… |
| L520.w2 | R | 4 |  | The same count of runs with a 95% interval above 0 over MoGe-2 (camera unknown, cut photos, published runs) when DIODE's places are its 6 scenes instead of its 20 scans. |
| L520.w3 | R | 2 |  | Number of the 18 published runs whose gain over MoGe-2 plus the constant .0407 has a 95% interval above 0 (MetricAnything and the largest Depth Pro 2). Camera unknown, cut photos, DIODE's 6 scenes as places. |
| L520.w4 | R | 0 |  | Number of the 18 published runs whose gain over MoGe-2, with the true camera for both, has a 95% interval above 0, with DIODE's 6 scenes as places (cut photos). |
| L522.2 | R | 4.9 [1.7, 8.3] |  | Smallest gain (%) in mean /e/ over the seven leave-one-benchmark-out cases, comparing MoGe-2 plus the constant .0407 (that is, e + .0407 per photo) with plain MoGe-2 (published run of [1]). Camera unknown, cut photos. In… |
| L522.3 | R | 23.3 [15.8, 30.0] |  | Smallest gain (%) in mean /e/ over the seven leave-one-benchmark-out cases, comparing the plain average of five models with MoGe-2. The five are MoGe-2, FoundationGeo-1.1, Depth Pro 2 L, UniDepthV2-L and UniK3D-L, all pu… |
| L522.4 | R | 10.7 [3.6, 16.5] |  | Smallest gain (%) in mean /e/ over the seven leave-one-benchmark-out cases, comparing the plain average of five models (MoGe-2, FoundationGeo-1.1, Depth Pro 2 L, UniDepthV2-L, UniK3D-L; published runs of [1]) with Metric… |
| L522.5 | R | 5.0 [.6, 9.1] |  | Gain (%) in mean /e/ of the published run of the MoGe-2 version that also predicts surface normals over the published MoGe-2 run (version without normals). True camera given to both (DIODE at 1,321 px), cut photos, six b… |
| L522.w1 | R | 3 |  | Number of the gains checked with one benchmark left out at a time (camera unknown, cut photos, published runs) that keep a 95% interval above 0 whichever of the seven benchmarks is left out: the constant .0407 over MoGe-… |
| L522.w2 | R | 3 |  | Number of the other checked gains that lose a 95% interval above 0 when some single benchmark is left out: the constant fitted on the other benchmarks (4.2%), the average of five over the largest Depth Pro 2 (12.8%), and… |
| L522.w3 | R | 2 |  | Smallest count, over the seven leave-one-benchmark-out cases, of the five runs ahead of MoGe-2 (MetricAnything, largest Depth Pro 2, UniK3D-L, FoundationGeo-1.1, Depth Pro 2 L) whose gain over MoGe-2 keeps a 95% interval… |
| L522.w4 | R | 5 |  | Largest count, over the seven leave-one-benchmark-out cases, of those five runs whose gain over MoGe-2 keeps a 95% interval above 0 (published runs, camera unknown, cut photos). |
| L522.w5 | R | 1 |  | Number of the 18 published runs whose gain over MoGe-2, with the true camera for both and cut photos, has a 95% interval above 0 when KITTI is left out (six benchmarks). That run is the largest Depth Pro 2, at 16.4% [1.8… |
| L522.w6 | R | 1 |  | Number of the 18 published runs whose gain over MoGe-2, with the true camera for both and cut photos, has a 95% interval above 0 when HAMMER is left out. That run is the MoGe-2 that also predicts surface normals, at 5.0%… |
| L536.2 | C | 1.1 |  | Relative shortfall, in %, of the focal length used for the width direction (1,321 px) against the width focal length measured from DIODE's photos (about 1,336 px). Two measuring methods were used; their results span 1.1 … |
| L536.3 | C | 1.2 |  | The upper end of the same range: the shortfall in % of the 1,321 px width focal length against the photo-measured width focal length, by the second of the two measuring methods. |
| L536.7 | R | 9.6 |  | Smallest point value, over the follow shares examined, of the gain in % (positive = less mean /e/). Compared: the plain average of five models (MoGe-2, FoundationGeo-1.1, Depth Pro 2 L, UniDepthV2-L, UniK3D-L; published … |
| L536.8 | R | 10.1 |  | Largest point value, over the follow shares examined, of the same gain (%, positive = less error): the average of five models against published MoGe-2, true camera, seven benchmarks, cut photos, photos equal within a set… |
| L536.9 | R | .13 |  | Smallest value, over the follow shares examined, of the lower end (in %) of the 95% interval of the L536.7/L536.8 gain. The interval comes from redrawing whole places: every photo of NYUv2, DDAD and iBims-1 is its own pl… |
| L536.10 | R | .73 |  | Largest value, over the follow shares examined, of the lower end (in %) of the same 95% interval, with the ten runs of draws pooled. |
| L536.11 | R | −.05 |  | Smallest lower end (in %) of the same 95% interval when each of the ten runs of draws is taken alone, over runs and follow shares. |
| L536.12 | R | .96 |  | Largest lower end (in %) of the same 95% interval when each of the ten runs of draws is taken alone, over runs and follow shares. |
| L536.13 | R | −.02 |  | Superseded first count, made under a rule fixed before it. It is the smallest lower end (in %) of the 95% interval of the true-camera gain of the average of five over MoGe-2 (S2 setting), in single runs of draws. In that… |
| L536.14 | R | 1.17 |  | Largest lower end (in %) of the same 95% interval in single runs of draws, in the superseded first count (MoGe-2 held still, the average of five corrected fully). |
| L536.w1 | C | 2 |  | Count of measuring methods behind the 1.1–1.2% width shortfall = 2. |
| L536.w2 | R | 0 |  | Count of verdicts that change when, on DIODE only, every model's size errors are corrected by a calculated share λ in [0,1] of the effect of the too-short width focal length. A verdict is whether the 95% interval lies ab… |
| L645.7 | R | 8.2 | L294.2 | Per-set gain on NYUv2 of MoGe-2 plus .0407 over the published MoGe-2, unknown camera, cut photos (published errors). Printed as 'a loss of 8.2%', so the gain is -8.2. |
| L645.8 | R | 11.4 [5.0, 17.2] | L294.3 | Per-set gain, in %, on NYUv2 of MoGe-2 plus .0407 over MoGe-2, unknown camera, whole photos (X22 run). Places are blocks of 8 photo numbers. Interval: 95%, from redrawing places. |
| L645.9 | R | −.7 | L294.5 | Per-set gain, in %, on DDAD of MoGe-2 plus .0407 over the published MoGe-2, unknown camera, cut photos (published errors). Gain convention: -.7 means .7% more error. |
| L645.10 | R | 10.8 [7.7, 13.9] | L294.4 | Per-set gain on DDAD of MoGe-2 plus .0407 over MoGe-2, unknown camera, whole photos (X22 run). Places are blocks of 80 frame numbers. Printed as 'a loss of 10.8% [7.7, 13.9]', so the gain is -10.8 [-13.9, -7.7]. |

### G03_lines (36 rows)

| id | kind | printed | dup of | description |
|---|---|---|---|---|
| L93.1 | R | .44 |  | Mean, over model pairs, of the correlation between two models' signed size errors e. Pairs: the 12 pairs that are in different lines but whose image encoders are of the same family. Models: the eight published models of … |
| L93.2 | C | 12 |  | Number of model pairs among the eight published models (Table 3 list) that are in different lines (Table 3 line table) and whose image encoders are of the same family. |
| L93.3 | R | .47 |  | As L93.1, but averaged over the 11 different-line pairs whose image encoders are of different families. Eight published models, seven benchmarks, cut photos, unknown camera. Unitless mean correlation. |
| L93.4 | C | 11 |  | Number of different-line pairs among the eight published models whose image encoders are of different families. |
| L93.5 | R | .46 |  | As L93.1 (the 12 different-line, same-encoder-family pairs of the eight published models; seven benchmarks; cut photos), but on the published true-camera runs of [1] (true focal length given). Unitless mean correlation. |
| L93.6 | R | .51 |  | As L93.3 (the 11 different-line, different-encoder-family pairs of the eight published models), on the published true-camera runs. Unitless mean correlation. |
| L93.7 | R | .47 |  | True camera only. Twelve models: the eight published models plus four available only with the true camera, per S1: Metric3D v2, Depth Anything 3, DepthVLM, and MetricAnything's depth-map model, which joins the MoGe line.… |
| L93.8 | C | 27 |  | Number of different-line, same-encoder-family pairs among the twelve true-camera models. |
| L93.9 | R | .43 |  | As L93.7, but over the 31 different-line pairs whose encoders are of different families (twelve models, true camera, seven benchmarks, cut photos). Unitless mean correlation. |
| L93.10 | C | 31 |  | Number of different-line, different-encoder-family pairs among the twelve true-camera models. |
| L93.w1 | C | 8 |  | Number of published models (runs of [1]) in the first encoder-family comparison. Presumably the fixed list of eight named under Table 3 (5.1). |
| L93.w2 | C | 4 |  | Number of further models available only with the true camera, added in the second comparison (12 models in all). |
| L216.2 | R | .141 [.128, .155] |  | Table 3, row 1 (unknown camera). Data: seven benchmarks (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; DIODE included), per-photo signed e = median ln(pred/true) from the published runs of [1], photos cut by the MoG… |
| L217.2 | R | .118 [.105, .131] |  | Table 3, row 2: same data, lines, weighting and interval as L216.2. For every one of the 6 pairs of the four Table 3 lines, average the two lines' per-photo signed errors with equal weights, take mean /e/ (photos within … |
| L217.3 | R | 16.8 [14.6, 19.1] |  | Table 3, gain of the added (second) line: percent cut in size error (mean /e/) when going from 1 line to 2 lines, positive = less error; same data, lines, weighting (NYUv2/DDAD/iBims-1 photos as own places) and paired 95… |
| L218.2 | R | .107 [.095, .120] |  | Table 3, row 3: mean over the 4 triples of Table 3 lines of the size error (mean /e/) of their equal-weight average; same data, weighting and interval as L216.2 (seven benchmarks incl. DIODE, unknown camera, loader-cut p… |
| L218.3 | R | 9.0 [7.5, 10.8] |  | Table 3, gain of the added (third) line: percent cut in size error from 2 to 3 lines, positive = less error; same data, weighting and paired place redraw as L216.2. |
| L219.2 | R | .101 [.089, .114] |  | Table 3, row 4: size error (mean /e/) of the equal-weight average of all four Table 3 lines (MoGe {MoGe-2, MoGe-3, MetricAnything}, Uni {UniDepthV2, UniK3D}, FoundationGeo, Depth Pro {Depth Pro, Depth Pro 2 without large… |
| L219.3 | R | 5.5 [4.4, 6.8] |  | Table 3, gain of the added (fourth) line: percent cut in size error from 3 to 4 lines, positive = less error; same data, weighting and paired place redraw as L216.2. |
| L221.1 | R | .112 |  | Size error (mean /e/, ln units) of MetricAnything alone (published point-map run of [1]) counted as in Table 3: seven benchmarks incl. DIODE, unknown camera, loader-cut photos, photos within place, places within set (NYU… |
| L221.2 | R | .108 |  | Size error (mean /e/, ln units) of the largest Depth Pro 2 ('H+' in [1], published run) alone, counted as in Table 3: seven benchmarks incl. DIODE, unknown camera, loader-cut photos, places within set (NYUv2/DDAD/iBims-1… |
| L221.w1 | A | 3 |  | Claim that the largest Depth Pro 2 alone (.108, L221.2) has about the same size error as the Table 3 mean over all averages of three lines (.107, L218.2). The difference is .001 ln units. |
| L225.1 | R | 5.8 [4.9, 7.0] |  | For pairs of two models of the same line (lines as in Table 3: within MoGe {MoGe-2, MoGe-3, MetricAnything}, within Uni {UniDepthV2, UniK3D}, within Depth Pro {Depth Pro, Depth Pro 2 without largest}): gain in % of the e… |
| L225.2 | R | 16.1 [14.2, 18.2] |  | Same as L225.1 but for pairs of two models from different Table 3 lines (MoGe, Uni, FoundationGeo, Depth Pro): gain in % of the pair's equal-weight average over the mean of the two members' size errors, positive = averag… |
| L225.w1 | R | 4 | L219.3 | Claim that the fourth line still helps: in Table 3 the gain from adding the fourth line is positive with its interval above 0 (5.5 [4.4, 6.8]); unknown camera, seven benchmarks, published runs of [1]. |
| L453.1 | R | 17.6 [14.7, 20.7] |  | Gain (%, positive = less error) from adding a second line, in the 'first count' grouping where FoundationGeo-1.1 is in the MoGe line. That grouping gives three lines without the camera: MoGe (MoGe-2, MoGe-3, MetricAnythi… |
| L453.2 | R | 9.5 [7.2, 12.1] |  | Same setup as L453.1 (first count: three lines MoGe incl. FoundationGeo-1.1, Uni, Depth Pro; published runs of [1], cut photos, unknown camera, seven benchmarks, places/sets equal). This is the gain (%) from adding the t… |
| L453.3 | R | 1.5 [1.1, 2.0] |  | Gain (%, positive = less error) from adding the seventh line. Setting: true camera for all models, published runs of [1] on loader-cut photos, seven benchmarks. FoundationGeo-1.1 is its own line as in Table 3, giving sev… |
| L453.4 | R | 2.5 [1.9, 3.2] |  | Same as L453.3 (seventh line added, true camera, seven-line grouping), but on six benchmarks without HAMMER, sets equal. |
| L453.5 | R | 1.1 [.7, 1.7] |  | Same as L453.3 (seventh line added, true camera), but on six benchmarks without DIODE. |
| L453.6 | R | 2.3 [1.5, 3.2] |  | Same as L453.4 (seventh line added, true camera, without HAMMER) and also without DIODE, so five benchmarks (NYUv2, KITTI, ETH3D, iBims-1, DDAD), sets equal. |
| L453.w1 | C | 3 |  | Number of lines among the unknown-camera models in the first count (FoundationGeo-1.1 in the MoGe line): MoGe, Uni, Depth Pro. |
| L453.w2 | C | 7 |  | Number of lines with the true camera when FoundationGeo-1.1 is its own line: the four of Table 3 plus Metric3D v2, Depth Anything 3 and DepthVLM. |
| L455.1 | R | −1.1 [−3.6, .8] |  | Effect of a common-origin label on the gain of a model pair, after allowing for the correlation of the two models' size errors. The pair gain is the cut (%) in mean /e/ of the two-model average against the better member,… |
| L455.2 | R | −2.3 [−4.5, −.3] |  | Same as L455.1 (coefficient of the common-origin label on pair gain vs better member, points per SD of the label, intervals from redrawing models), with FoundationGeo-1.1 counted in the MoGe family. |
| L455.3 | R | −4.2 [−5.6, −2.3] |  | Same as L455.1, with the line table fixed first used as the label (this value was computed later). |

### G04_table4 (90 rows)

| id | kind | printed | dup of | description |
|---|---|---|---|---|
| L77.3 | C | 20 | L239.1 | Number of places (scans) in DIODE, one scan = one place, on the MoGe benchmark's DIODE photos. |
| L229.w1 | R | 3 |  | Count of the ten Table 4 sets (unknown camera, loader-cut photos, lines of 3.2) on which the truth scatter needed for the whole c_place, s = sqrt(mean((a−ā)(b−b̄))), exceeds the RMS place scatter of the steadier line, mi… |
| L233.1 | C | 100 |  | Number of places of iBims-1 in Table 4. Each photo is its own place, so this is the number of iBims-1 photos in the MoGe benchmark. |
| L233.2 | R | −.058 |  | Table 4, iBims-1 (published runs of [1], unknown camera, loader-cut photos; 100 places, one photo each). MoGe line = MoGe-2 + MetricAnything. Per place a = mean of the two members' signed e. Value = mean of a over places… |
| L233.3 | R | −.007 |  | Table 4, iBims-1 (published runs of [1], unknown camera, loader-cut photos, 100 places = photos). Uni line = UniDepthV2-L + UniK3D-L. Per place b = mean of the two members' signed e. Value = mean of b over places (ln uni… |
| L233.4 | R | .69 [.45, .81] |  | Table 4, iBims-1, c = 2·mean(a·b)/(mean(a²)+mean(b²)), means over the 100 places (photos). a = MoGe-line place error (mean of MoGe-2 and MetricAnything signed e), b = Uni-line place error (UniDepthV2-L, UniK3D-L). Publis… |
| L233.5 | R | .73 [.46, .82] |  | Table 4, iBims-1, c_place: c computed on a − ā and b − b̄ (each line's set average over places subtracted). Same data, lines and 95% place redraw as L233.4. |
| L233.6 | R | .129 |  | Table 4, iBims-1, truth scatter (ln units, RMS over places): the place-to-place truth error, unrelated to the models, that alone would give the printed c_place. By section 3.4, s² = c_place·(mean((a−ā)²)+mean((b−b̄)²))/2… |
| L233.7 | R | −27.6 [−38.1, −15.4] |  | Table 4, iBims-1, against the better line: 100·(1 − RMS((a+b)/2) / min(RMS(a), RMS(b))), RMS over the 100 places of the uncentred line place errors. The average of the two lines is (a+b)/2 per place. Positive = average b… |
| L234.1 | C | 50 |  | Number of places of DDAD in Table 4: blocks of 80 frame numbers (section 3.1) over its 1,000 photos. The S5 photo-as-place exception is not used in Table 4. |
| L234.2 | R | −.024 |  | Table 4, DDAD (published runs of [1], unknown camera, loader-cut photos; 50 places = blocks of 80 frame numbers; photos equal within place). Set average over places of the MoGe-line place error a (mean of MoGe-2 and Metr… |
| L234.3 | R | −.045 |  | Table 4, DDAD (as L234.2). Set average over the 50 places of the Uni-line place error b (mean of UniDepthV2-L and UniK3D-L signed e), ln units. |
| L234.4 | R | .61 [.47, .72] |  | Table 4, DDAD, c = 2·mean(ab)/(mean(a²)+mean(b²)) over the 50 places (blocks of 80 frame numbers). Lines of 3.2, published runs of [1], unknown camera, loader-cut photos. 95% interval from redrawing places (blocks). |
| L234.5 | R | .49 [.30, .63] |  | Table 4, DDAD, c_place: c on a − ā, b − b̄ over the 50 places. Same data and place redraw as L234.4. |
| L234.6 | R | .034 |  | Table 4, DDAD, truth scatter: s = sqrt(c_place·(mean((a−ā)²)+mean((b−b̄)²))/2) = sqrt(mean((a−ā)(b−b̄))) over the 50 places, ln units. This is the place-to-place truth error that alone would give c_place. No †. |
| L234.7 | R | −8.5 [−26.6, 6.5] |  | Table 4, DDAD, against the better line: 100·(1 − RMS((a+b)/2)/min(RMS(a), RMS(b))) over the 50 places; positive = average better. Published runs of [1], unknown camera, loader-cut photos. 95% place redraw. |
| L235.1 | C | 7 |  | Number of places (scenes) of HAMMER in Table 4. |
| L235.2 | R | +.051 |  | Table 4, HAMMER (published runs of [1], unknown camera, loader-cut photos; 7 places = scenes). Set average over places of the MoGe-line place error a (MoGe-2, MetricAnything), signed, ln units, positive = too far. |
| L235.3 | R | +.228 |  | Table 4, HAMMER (as L235.2). Set average over the 7 places of the Uni-line place error b (UniDepthV2-L, UniK3D-L), signed, ln units. |
| L235.4 | R | .60 [−.36, .88] |  | Table 4, HAMMER, c = 2·mean(ab)/(mean(a²)+mean(b²)) over the 7 places. Lines of 3.2, published runs of [1], unknown camera, loader-cut photos. 95% interval exact, from all possible redraws of the 7 places. |
| L235.5 | R | .77 [.04, .94] |  | Table 4, HAMMER, c_place: c on a − ā, b − b̄ over the 7 places. Same data. 95% interval exact over all possible place redraws. |
| L235.6 | R | .149 |  | Table 4, HAMMER, truth scatter s = sqrt(mean((a−ā)(b−b̄))) = sqrt(c_place·(mean((a−ā)²)+mean((b−b̄)²))/2) over the 7 places, ln units. No †. |
| L235.7 | R | −16.2 [−52.5, 19.5] |  | Table 4, HAMMER, against the better line: 100·(1 − RMS((a+b)/2)/min(RMS(a), RMS(b))) over the 7 places; positive = average better. Published runs of [1], unknown camera, loader-cut photos. 95% interval exact over all pla… |
| L236.2 | R | −.079 |  | Table 4, FIORD (our own runs of the Table 1 test, 92 views, unknown camera, loader-cut photos; 4 places = scenes; photos equal within place). Set average over places of the MoGe-line place error a (mean of MoGe-2 and Met… |
| L236.3 | R | −.082 |  | Table 4, FIORD (as L236.2). Set average over the 4 places of the Uni-line place error b (UniDepthV2-L, UniK3D-L), ln units. |
| L236.4 | R | .60 [−.51, .73] |  | Table 4, FIORD, c = 2·mean(ab)/(mean(a²)+mean(b²)) over the 4 places. Our own runs (Table 1 test), unknown camera, loader-cut photos, lines of 3.2. 95% interval exact, from all possible redraws of the 4 places. |
| L236.5 | R | .41 [−.85, .98] |  | Table 4, FIORD, c_place: c on a − ā, b − b̄ over the 4 places. Same data; exact interval over all redraws. |
| L236.6 | R | .076 |  | Table 4, FIORD, truth scatter s = sqrt(mean((a−ā)(b−b̄))) over the 4 places, ln units. Marked †: s exceeds the RMS place scatter of the steadier line. |
| L236.7 | R | −31.5 [−66.4, 41.6] |  | Table 4, FIORD, against the better line: 100·(1 − RMS((a+b)/2)/min(RMS(a), RMS(b))) over the 4 places; positive = average better. Our own runs, unknown camera, loader-cut photos. 95% interval exact over all place redraws… |
| L237.2 | R | −.295 |  | Table 4, ZEDD (our own runs of the Table 1 test, unknown camera, loader-cut photos; 46 places). Set average over places of the MoGe-line place error a (mean of MoGe-2 and MetricAnything signed e), ln units, negative = to… |
| L237.3 | R | −.016 |  | Table 4, ZEDD (as L237.2). Set average over the 46 places of the Uni-line place error b (UniDepthV2-L, UniK3D-L), ln units. |
| L237.4 | R | .55 [.36, .72] |  | Table 4, ZEDD, c = 2·mean(ab)/(mean(a²)+mean(b²)) over the 46 places. Own runs, unknown camera, loader-cut photos, lines of 3.2. 95% interval from redrawing places. |
| L237.5 | R | .71 [.56, .86] |  | Table 4, ZEDD, c_place: c on a − ā, b − b̄ over the 46 places. Same data and place redraw. |
| L237.6 | R | .286 |  | Table 4, ZEDD, truth scatter s = sqrt(mean((a−ā)(b−b̄))) = sqrt(c_place·(mean((a−ā)²)+mean((b−b̄)²))/2) over the 46 places, ln units. No †. |
| L237.7 | R | −2.0 [−28.9, 13.4] |  | Table 4, ZEDD, against the better line: 100·(1 − RMS((a+b)/2)/min(RMS(a), RMS(b))) over the 46 places; positive = average better. Own runs, unknown camera, loader-cut photos. 95% place redraw. |
| L238.1 | C | 157 |  | Number of places of NYUv2 in Table 4: blocks of 8 photo numbers (section 3.1) over its 654 test photos. The S5 photo-as-place exception is not used in Table 4. |
| L238.2 | R | −.003 |  | Table 4, NYUv2 (published runs of [1], unknown camera, loader-cut photos; 157 places = blocks of 8 photo numbers; photos equal within place). Set average over places of the MoGe-line place error a (MoGe-2, MetricAnything… |
| L238.3 | R | +.076 |  | Table 4, NYUv2 (as L238.2). Set average over the 157 places of the Uni-line place error b (UniDepthV2-L, UniK3D-L), ln units, positive = too far. |
| L238.4 | R | .40 [.24, .52] |  | Table 4, NYUv2, c = 2·mean(ab)/(mean(a²)+mean(b²)) over the 157 places (blocks of 8 photo numbers). Published runs of [1], unknown camera, loader-cut photos, lines of 3.2. 95% interval from redrawing places (blocks). |
| L238.5 | R | .77 [.69, .84] |  | Table 4, NYUv2, c_place: c on a − ā, b − b̄ over the 157 places. Same data and block redraw. |
| L238.6 | R | .053 |  | Table 4, NYUv2, truth scatter s = sqrt(mean((a−ā)(b−b̄))) over the 157 places, ln units. No †. |
| L238.7 | R | −8.2 [−18.4, 1.5] |  | Table 4, NYUv2, against the better line: 100·(1 − RMS((a+b)/2)/min(RMS(a), RMS(b))) over the 157 places; positive = average better. Published runs of [1], unknown camera, loader-cut photos. 95% block redraw. |
| L239.1 | C | 20 |  | Number of places of DIODE in Table 4: one per scan, 20 scans (from 6 scenes, S5). |
| L239.2 | R | −.113 |  | Table 4, DIODE (published runs of [1], unknown camera; the loader changes nothing on DIODE; 20 places = scans). Set average over places of the MoGe-line place error a (MoGe-2, MetricAnything), ln units, negative = too ne… |
| L239.3 | R | −.041 |  | Table 4, DIODE (as L239.2). Set average over the 20 scans of the Uni-line place error b (UniDepthV2-L, UniK3D-L), ln units. |
| L239.4 | R | .30 [−.12, .69] |  | Table 4, DIODE, c = 2·mean(ab)/(mean(a²)+mean(b²)) over the 20 places (scans). Published runs of [1], unknown camera, lines of 3.2. 95% interval from redrawing scans. |
| L239.5 | R | .14 [−.20, .46] |  | Table 4, DIODE, c_place: c on a − ā, b − b̄ over the 20 scans. Same data and scan redraw. |
| L239.6 | R | .047 |  | Table 4, DIODE, truth scatter s = sqrt(mean((a−ā)(b−b̄))) over the 20 scans, ln units. No †. |
| L239.7 | R | 13.1 [−7.4, 27.6] |  | Table 4, DIODE, against the better line: 100·(1 − RMS((a+b)/2)/min(RMS(a), RMS(b))) over the 20 scans; positive = average better. Published runs of [1], unknown camera. 95% scan redraw. |
| L240.1 | C | 10 |  | Number of places of ETH3D in Table 4 (presumably scenes). |
| L240.2 | R | −.004 |  | Table 4, ETH3D (published runs of [1], unknown camera, loader-cut photos; 10 places). Set average over places of the MoGe-line place error a (MoGe-2, MetricAnything), ln units. |
| L240.3 | R | +.105 |  | Table 4, ETH3D (as L240.2). Set average over the 10 places of the Uni-line place error b (UniDepthV2-L, UniK3D-L), ln units, positive = too far. |
| L240.4 | R | .09 [−.51, .66] |  | Table 4, ETH3D, c = 2·mean(ab)/(mean(a²)+mean(b²)) over the 10 places. Published runs of [1], unknown camera, loader-cut photos, lines of 3.2. 95% interval exact, from all possible redraws of the 10 places. |
| L240.5 | R | .20 [−.51, .67] |  | Table 4, ETH3D, c_place: c on a − ā, b − b̄ over the 10 places. Same data; exact interval over all redraws. |
| L240.6 | R | .041 |  | Table 4, ETH3D, truth scatter s = sqrt(mean((a−ā)(b−b̄))) over the 10 places, ln units. No †. |
| L240.7 | R | −16.8 [−97.3, 19.2] |  | Table 4, ETH3D, against the better line: 100·(1 − RMS((a+b)/2)/min(RMS(a), RMS(b))) over the 10 places; positive = average better. Published runs of [1], unknown camera, loader-cut photos. 95% interval exact over all pla… |
| L241.2 | R | −.036 |  | Table 4, RELLIS-3D (our own runs of the Table 1 test, 200 photos, unknown camera, loader-cut photos; 20 places = blocks of time; photos equal within place). Set average over places of the MoGe-line place error a (MoGe-2,… |
| L241.3 | R | +.151 |  | Table 4, RELLIS-3D (as L241.2). Set average over the 20 blocks of the Uni-line place error b (UniDepthV2-L, UniK3D-L), ln units, positive = too far. |
| L241.4 | R | −.24 [−.47, −.04] |  | Table 4, RELLIS-3D, c = 2·mean(ab)/(mean(a²)+mean(b²)) over the 20 places (blocks of time). Own runs, unknown camera, loader-cut photos, lines of 3.2 (all four models). 95% interval from redrawing blocks, not whole drive… |
| L241.5 | R | .35 [−.15, .84] |  | Table 4, RELLIS-3D, c_place: c on a − ā, b − b̄ over the 20 blocks. Same data; 95% block redraw. |
| L241.6 | R | .039 |  | Table 4, RELLIS-3D, truth scatter s = sqrt(mean((a−ā)(b−b̄))) over the 20 blocks, ln units. No †. |
| L241.7 | R | −25.2 [−101.7, 18.6] |  | Table 4, RELLIS-3D, against the better line: 100·(1 − RMS((a+b)/2)/min(RMS(a), RMS(b))) over the 20 blocks; positive = average better. Own runs, unknown camera, loader-cut photos. 95% block redraw. |
| L242.1 | C | 28 |  | Number of places of KITTI in Table 4 (presumably drives). |
| L242.2 | R | −.128 |  | Table 4, KITTI (published runs of [1], unknown camera, loader-cut photos (59% of a photo left); 28 places). Set average over places of the MoGe-line place error a (MoGe-2, MetricAnything), ln units, negative = too near. |
| L242.3 | R | +.047 |  | Table 4, KITTI (as L242.2). Set average over the 28 places of the Uni-line place error b (UniDepthV2-L, UniK3D-L), ln units, positive = too far. |
| L242.4 | R | −.32 [−.71, −.05] |  | Table 4, KITTI, c = 2·mean(ab)/(mean(a²)+mean(b²)) over the 28 places. Published runs of [1], unknown camera, loader-cut photos, lines of 3.2. 95% interval from redrawing places. |
| L242.5 | R | .69 [.31, .81] |  | Table 4, KITTI, c_place: c on a − ā, b − b̄ over the 28 places. Same data and place redraw. |
| L242.6 | R | .046 |  | Table 4, KITTI, truth scatter s = sqrt(mean((a−ā)(b−b̄))) over the 28 places, ln units. Marked †: s exceeds the RMS place scatter of the steadier line (.041 per line 251). |
| L242.7 | R | −3.3 [−52.8, 46.3] |  | Table 4, KITTI, against the better line: 100·(1 − RMS((a+b)/2)/min(RMS(a), RMS(b))) over the 28 places; positive = average better (here the Uni line is better, line 245). Published runs of [1], unknown camera, loader-cut… |
| L245.3 | R | .04 | L235.5 | Lower end of the 95% interval of c_place on HAMMER (7 places) in the Table 4 setting (unknown camera, loader-cut photos, published runs of [1]). The interval comes from exact enumeration of all redraws of the 7 places. |
| L247.1 | R | .71 [.56, .86] | L237.5 | c_place on ZEDD (46 places = scenes) in the Table 4 setting (our own runs, unknown camera, loader-cut photos). The 95% interval comes from redrawing the 46 places. |
| L247.2 | R | .35 [−.15, .84] | L241.5 | c_place on RELLIS-3D (20 places = blocks of time) in the Table 4 setting (our own runs, unknown camera, loader-cut photos). The 95% interval comes from redrawing the 20 places. |
| L247.3 | R | .41 [−.85, .98] | L236.5 | c_place on FIORD (4 places = scenes) in the Table 4 setting (our own runs, unknown camera, loader-cut photos). The 95% interval is exact, from all possible draws of the 4 places. |
| L251.8 | R | .69 | L242.5 | c_place on KITTI (28 places) in the Table 4 setting. |
| L251.11 | R | .73 | L233.5 | c_place on iBims-1 (100 places) in the Table 4 setting. |
| L251.12 | R | .149 | L235.6 | Truth scatter needed on HAMMER (7 places), Table 4 setting: sqrt(mean over places of a'·b'). |
| L251.13 | R | .286 | L237.6 | Truth scatter needed on ZEDD (46 places), Table 4 setting: sqrt(mean over places of a'·b'). |
| L251.14 | R | .039 | L241.6 | Smallest needed truth scatter among the four sets with no clear place part (DIODE .047, ETH3D .041, RELLIS-3D .039, FIORD .076). This is the RELLIS-3D value in Table 4. |
| L251.15 | R | .076 | L236.6 | Largest needed truth scatter among those four sets: the FIORD value in Table 4 (marked †). |
| L251.17 | R | .41 | L236.5 | c_place on FIORD (4 places) in the Table 4 setting. |
| L255.1 | R | −.24 | L241.4 | c on RELLIS-3D (20 places), Table 4 setting, all four models. |
| L255.4 | R | .35 | L241.5 | c_place on RELLIS-3D with all four models. |
| L255.10 | R | .49 | L234.5 | c_place on DDAD (50 places) with all four models, Table 4 setting. |
| L292.w4 | C | 7 | L235.1 | Number of places (scenes) in HAMMER: 7. |
| L297.w1 | C | 7 | L235.1 | Number of places (scenes) in HAMMER: 7. |
| L298.w1 | C | 10 | L240.1 | Number of places (scenes) in ETH3D: 10. |
| L453.w3 | C | 7 | L235.1 | Number of places (scenes) in HAMMER. |
| L520.1 | C | 20 | L239.1 | Number of DIODE scans, which are DIODE's places in this paper. Count. |
| L568.7 | R | .73 | L233.5 | Table 4 c_place of iBims-1 (unknown camera, the two lines, places = photos). |
| L649.6 | R | .40 [.24, .52] | L238.4 | c (no set average removed) of the MoGe line vs the Uni line on NYUv2, cut photos (published errors), unknown camera. Places are blocks of 8 photo numbers. Interval: 95%, from redrawing places. |

### G05_sec53_text (56 rows)

| id | kind | printed | dup of | description |
|---|---|---|---|---|
| L16.w4 | R | 5 |  | Count of the seven benchmarks on which c_place of the MoGe line vs the Uni line (unknown camera) has a 95% interval wholly above 0 in both feedings. Cut photos use the published runs (Table 4); whole photos use our runs … |
| L16.w5 | R | 2 |  | Count of the seven benchmarks on which that c_place interval includes 0: DIODE (.14 [-.20, .46]) and ETH3D (.20 [-.51, .67]) in Table 4. |
| L16.w6 | C | 7 | L253.w1 | Number of the ten sets of Table 4 on which the later check of S7 gave the outcome 'cannot be judged': KITTI, DDAD, RELLIS-3D, ETH3D, HAMMER, ZEDD, FIORD. In that check, two readers judged measured depth drawn onto photos… |
| L245.1 | R | 42 |  | Cut on KITTI, Table 4 setting (unknown camera; photos turned and cut by the MoGe loader; per-photo errors from the published runs of [1]; 28 places). Per photo e = median over pixels of ln(pred/true). A model's place err… |
| L245.w1 | R | 4 |  | Number of the ten Table 4 sets whose 95% c_place interval includes 0. Setting: unknown camera, loader-cut photos, places redrawn, exact enumeration for HAMMER, ETH3D and FIORD. c_place = 2·mean(a'b')/(mean(a'^2)+mean(b'^… |
| L245.w2 | R | 5 |  | Number of benchmarks, among the six rerun on whole uncut photos (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; own run, unknown camera), whose 95% c_place interval lies above 0. The text says these are the same five benchm… |
| L247.w1 | C | 0 |  | Number of the training-data lists that the authors could read which name ZEDD, RELLIS-3D or FIORD. 'None' = 0. |
| L247.w2 | R | 1 |  | Number of the three unlisted sets (ZEDD, RELLIS-3D, FIORD) whose 95% c_place interval lies above 0 in the Table 4 setting. Only ZEDD. |
| L247.w3 | R | 2 |  | Number of the three unlisted sets whose 95% c_place interval includes 0 in the Table 4 setting: RELLIS-3D and FIORD. |
| L251.2 | R | .034 [.022, .043] |  | Truth scatter needed on DDAD (50 places = blocks of 80 frame numbers; Table 4 setting, unknown camera, published runs of [1], loader-cut photos). This is the RMS, in ln units, of a place-to-place error of the measured de… |
| L251.3 | R | .053 [.044, .061] |  | Truth scatter needed on NYUv2 (157 places = blocks of 8 photo numbers; Table 4 setting). s = sqrt(mean over places of a'·b') = sqrt(c_place · (mean(a'^2)+mean(b'^2))/2), in ln units, where a' and b' are the centred place… |
| L251.4 | A | 3 |  | The DDAD truth scatter of .034 ln units expressed as a percent depth error: exp(.034) − 1 ≈ 3.5% (about 3.4% if read linearly). Printed as 'about 3' %. |
| L251.5 | A | 5 |  | The NYUv2 truth scatter of .053 ln units expressed as a percent depth error: exp(.053) − 1 ≈ 5.4%. Printed as 'about 5%'. |
| L251.6 | R | .041 |  | Largest truth scatter possible on KITTI (28 places; Table 4 setting): the scatter of the steadier line, min(sqrt(mean(a'^2)), sqrt(mean(b'^2))). Here a' and b' are the MoGe-line and Uni-line place errors minus each line'… |
| L251.7 | R | .56 |  | Part of KITTI's c_place that a truth error of the largest possible scatter would produce alone: s_max^2 / V', where s_max is from L251.6 and V' = (mean(a'^2)+mean(b'^2))/2. Expressed in c_place units, out of the .69 tota… |
| L251.9 | R | .113 |  | Largest truth scatter possible on iBims-1 (100 places, every photo its own place; Table 4 setting): min over the two lines of the RMS of the place errors minus that line's set average. ln units. |
| L251.10 | R | .56 |  | Part of iBims-1's c_place that a truth error of the largest possible scatter (.113) would produce alone: s_max^2 / ((mean(a'^2)+mean(b'^2))/2), out of the .73 total. |
| L251.16 | R | .22 |  | Part of FIORD's c_place (4 places; Table 4 setting) that a truth error of the largest possible scatter would produce alone: s_max^2 / ((mean(a'^2)+mean(b'^2))/2), with s_max = min of the two lines' centred RMS over place… |
| L251.18 | R | 21 |  | Lowest, over the three † sets (iBims-1, KITTI, FIORD), of the share of place redraws in which a wrong truth could give all of c_place. Places are redrawn with replacement within the set; c_place quantities are recomputed… |
| L251.19 | R | 30 |  | Highest, over the three † sets (iBims-1, KITTI, FIORD), of the share of place redraws in which the needed truth scatter does not exceed the largest possible one. In %. |
| L251.w1 | R | 6 |  | Number of the ten Table 4 sets (unknown camera, loader-cut photos) whose 95% c_place interval lies entirely above 0: iBims-1, DDAD, HAMMER, ZEDD, NYUv2 and KITTI. |
| L251.w2 | R | 4 | L245.w1 | Number of the ten Table 4 sets whose 95% c_place interval includes 0: DIODE, ETH3D, RELLIS-3D and FIORD. |
| L251.w3 | R | 3 |  | Number of the ten Table 4 sets where the needed truth scatter exceeds the largest possible one (marked † in Table 4): iBims-1, KITTI and FIORD. |
| L251.w4 | C | 0 |  | Number of published figures the authors found for a place-to-place error in the distance of the measured depth of these sets. 'None' = 0. |
| L251.w6 | C | 0 |  | Number of the cited papers on calibration doubts ([58], [59], [60]) that test the distances of the laser. 'None' = 0, by the authors' reading. |
| L253.1 | C | ~6 |  | Misfit that matters on KITTI and DDAD: an up/down misfit of the measured depth, in pixels of the photos as used, different from place to place, that would alone give the Table 4 truth scatter (worked out on 24 other phot… |
| L253.4 | C | 5 |  | Number of photos without a planted fault that both readers called right on each of NYUv2, iBims-1 and DIODE: 5 of 5 on each set. |
| L253.w1 | C | 7 |  | Number of the ten Table 4 sets on which the later check of S7 gave the outcome 'cannot be judged'. In that check two agent readers judged measured depth drawn on photos, with up/down faults planted under S7's outcome rul… |
| L253.w2 | C | 1 |  | Number of the two size-1 planted faults (about 6 px) that each reader missed, per set, on KITTI and DDAD. A fault counts as found if the reader calls the photo wrong and names the right side within 45°. |
| L253.w4 | C | 1 |  | Number of the four planted faults on RELLIS-3D that each reader found (called wrong with the right side within 45°). |
| L253.w6 | C | 4 |  | On each of NYUv2, iBims-1 and DIODE, the number of the 4 planted faults that both readers found: all of them, i.e. 4 of 4 readings at size 1 and 4 of 4 at double size. |
| L255.2 | R | .90 [.76, .98] |  | c on RELLIS-3D (20 places; our own runs, unknown camera, loader-cut photos) without MoGe-2. The MoGe line is MetricAnything alone; the Uni line is the mean of the UniDepthV2-L and UniK3D-L place errors. c = 2·mean(ab)/(m… |
| L255.3 | R | −.78 [−.89, −.65] |  | c on RELLIS-3D (20 places) without MetricAnything. The MoGe line is MoGe-2 alone; the Uni line is the mean of UniDepthV2-L and UniK3D-L. Same setting and interval method as L255.2. |
| L255.5 | R | .35 |  | c_place on RELLIS-3D (20 places) without MoGe-2: MoGe line = MetricAnything alone, Uni line = mean of UniDepthV2-L and UniK3D-L, each centred on its set average over places. |
| L255.6 | R | .34 |  | c_place on RELLIS-3D without MetricAnything: MoGe line = MoGe-2 alone, Uni line = mean of the two Uni models. |
| L255.7 | R | .42 |  | c_place on RELLIS-3D without UniDepthV2-L: Uni line = UniK3D-L alone, MoGe line = mean of MoGe-2 and MetricAnything. |
| L255.8 | R | .23 |  | c_place on RELLIS-3D without UniK3D-L: Uni line = UniDepthV2-L alone, MoGe line = mean of MoGe-2 and MetricAnything. |
| L255.11 | R | .29 [−.07, .56] |  | c_place on DDAD (50 places = blocks of 80 frame numbers; published runs of [1], unknown camera, loader-cut photos) without UniDepthV2-L. Uni line = UniK3D-L alone; MoGe line = mean of MoGe-2 and MetricAnything; both cent… |
| L255.w1 | R | 5 |  | Number of the five RELLIS-3D c_place values (all four models, and without each of MoGe-2, MetricAnything, UniDepthV2-L and UniK3D-L) whose 95% place-redraw interval includes 0. All five do. |
| L255.w2 | R | 7 |  | With the true camera (models given the true focal length; published true-camera runs of [1] for the seven benchmarks and our own runs for ZEDD, RELLIS-3D and FIORD; loader-cut photos; DIODE at 1,321 px), the number of th… |
| L255.w3 | R | 4 |  | With the true camera, the number of the ten Table 4 sets whose 95% interval of c (uncentred) lies above 0: iBims-1, HAMMER, ZEDD and RELLIS-3D. |
| L257.1 | R | .131 |  | Root mean square error over places of the average of the two lines, (a+b)/2, where a and b are the signed, uncentred place errors of the MoGe and Uni lines. Table 4 setting (unknown camera, loader-cut photos, places as i… |
| L257.2 | R | .145 |  | RMSE over places of the MoGe line's signed place error a (mean of MoGe-2 and MetricAnything), aggregated over the ten Table 4 sets with sets equal. Unknown camera, ln units. |
| L257.3 | R | .163 |  | RMSE over places of the Uni line's signed place error b (mean of UniDepthV2-L and UniK3D-L), aggregated over the ten Table 4 sets with sets equal. Unknown camera, ln units. |
| L257.4 | R | 9.8 [2.0, 18.9] |  | Lead of the average of the two lines over the MoGe line across the ten Table 4 sets (unknown camera): 1 − RMSE(avg)/RMSE(MoGe line) in %, positive meaning the average has less error. The 95% interval comes from redrawing… |
| L257.w1 | R | 6 |  | Number of the ten Table 4 sets (unknown camera) on which the MoGe line alone has a lower RMSE over places than the average of the two lines (a+b)/2. |
| L257.w2 | R | 0 |  | Number of the nine Table 4 sets other than DIODE on which the average (a+b)/2 has a lower RMSE over places (point value) than the better of the two lines. 'None' = 0. |
| L352.1 | R | ~3 | L251.4 | DDAD, unknown camera, photos cut by the MoGe loader, MoGe line (mean of MoGe-2 and MetricAnything) vs Uni line (mean of UniDepthV2-L and UniK3D-L), errors per place (DDAD photos as places per S5?). The truth scatter that… |
| L352.2 | R | 5 | L251.5 | NYUv2, as for L352.1: the truth scatter that alone would give the whole c_place = .053 ln units (Table 4), printed as 'about 5%'. Places are blocks of 8 photo numbers (157 places). |
| L352.3 | R | 4 | L251.6 | KITTI, unknown camera, cut photos, MoGe line vs Uni line by place (28 places): the largest truth scatter possible, .041 ln units, printed as 'one of 4%'. This is bounded by the scatter of the steadier line's place errors… |
| L368.w1 | R | 5 |  | Seven benchmarks, unknown camera, photos cut by the MoGe loader: the number on which c_place between the MoGe line and the Uni line (place errors, set averages removed) has a 95% interval wholly above 0 = five (NYUv2, KI… |
| L368.w2 | R | 2 |  | Of the seven benchmarks, the number on which the c_place interval includes 0 ('not clearly') = two (DIODE .14 [-.20, .46], ETH3D .20 [-.51, .67]). |
| L374.w1 | R | 0 |  | Ten exposed sets of Table 4, unknown camera, cut photos: the number of sets on which the average of the two lines has a cut in root mean square error over places, against the better line, whose 95% interval lies wholly a… |
| L568.6 | R | ≤ .56 | L251.10 | iBims-1: c_place that the largest possible truth scatter (.113 ln units, the scatter of the steadier line) would give by itself, against the observed c_place of .73 (Table 4, unknown camera). |
| L649.4 | R | .46 [.26, .61] | L245.4 | c_place of the MoGe line vs the Uni line on DDAD (places = blocks of 80 frame numbers), whole photos, unknown camera. Defined as in L649.1. Interval: 95%, from redrawing places. |
| L649.5 | R | .78 [.12, .94] | L245.5 | c_place of the MoGe line vs the Uni line on HAMMER (7 places = scenes), whole photos, unknown camera. Defined as in L649.1. Interval: exact 95%, from all possible redraws of the 7 places (7^7), as in Table 4. |

### G06_sec51_table1 (105 rows)

| id | kind | printed | dup of | description |
|---|---|---|---|---|
| L16.10 | C | 338 | L163.1 | Number of photos of the three later sets scored in Table 1: ZEDD 46 + RELLIS-3D 200 + FIORD 92 = 338. Count. |
| L16.11 | C | 70 | L163.2 | Number of places of the three later sets: ZEDD 46 scenes + RELLIS-3D 20 time blocks + FIORD 4 scenes = 70. Count. |
| L16.12 | R | 16.5 [5.2, 27.6] | L163.5 | Gain (%) of the fixed average of four models (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L; per-pixel mean of ln predicted depth, equal weights; e computed from the averaged map) over MetricAnything, the mod… |
| L39.2 | R | 16.5 [5.2, 27.6] | L163.5 | Same as L16.12: gain of the fixed four-model average (log-depth mean of MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L) over MetricAnything. Unknown camera, cut photos, ZEDD/RELLIS-3D/FIORD, places within set … |
| L39.3 | R | 8.1 [−8.2, 21.1] | L171.4 | Gain (%) of the fixed four-model average over UniK3D-L. UniK3D-L is the model with the lowest point-value avg/e/ among the five that we ran on these photos (four members and MoGe-2; Depth Pro 2 not run). Unknown camera, … |
| L39.w1 | R | 1 |  | Count of members of the four-model average that alone have clearly less size error than the average when all get the true camera, on the three later sets (cut photos, standard weighting, 95% place-redrawn interval). UniD… |
| L142.1 | C | 338 | L163.1 | Number of photos of the three later sets used in Table 1 (ZEDD 46 + RELLIS-3D 200 + FIORD 92), cut by the MoGe loader. |
| L142.2 | C | 70 | L163.2 | Number of places (units) of the three later sets: ZEDD 46 scenes + RELLIS-3D 20 time blocks + FIORD 4 scenes. |
| L142.3 | C | 46 | L160.2 | Number of ZEDD places (scenes), each photo its own scene. |
| L142.4 | C | 20 | L161.2 | Number of RELLIS-3D places (blocks of time on one campus). |
| L142.5 | C | 4 | L162.2 | Number of FIORD places (scenes, on another campus). |
| L144.1 | C | 215 | L169.5 | Number of photos of TUM-Ref, published with [1]. |
| L152.1 | R | .146 |  | Size error (average /e/, e = median over measured pixels of ln(pred/true depth), ln units) of MoGe-2, published per-photo run of [1], on the seven benchmarks (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; 4,325 phot… |
| L152.2 | R | .126 |  | Size error (average /e/, ln units) of a per-set chosen model on the seven benchmarks, unknown camera, cut photos, published runs of [1]. For each benchmark, the model is chosen from a fixed list of eight (the models name… |
| L152.3 | R | .097 |  | Size error (average /e/, ln units) of a plain equal-weight average of five models (MoGe-2, FoundationGeo-1.1, Depth Pro 2 L, UniDepthV2-L, UniK3D-L), published runs of [1], seven benchmarks, unknown camera, cut photos; p… |
| L152.4 | R | 22.7 [17.6, 27.1] |  | Gain (%) = 100*(1 - E_avg5/E_chosen), positive = less error, of the five-model average (L152.3) over the per-set chosen models (L152.2), seven benchmarks, unknown camera, cut photos, published runs of [1], photos equal w… |
| L152.5 | R |  [10.1, 33.2] |  | Alternative 95% interval for the gain 22.7% of L152.4 (five-model average over the leave-one-set-out chosen models, seven benchmarks, unknown camera, cut photos, photos equal within set, sets equal), in which the leave-o… |
| L152.6 | R | 15.6 [9.6, 20.3] |  | Gain (%) of the five-model average (L152.3) over MetricAnything (published run of [1]), seven benchmarks, unknown camera, cut photos, photos equal within a set, sets equal; positive = less error. Interval: places redrawn… |
| L152.7 | R | 12.8 [2.9, 22.7] |  | Gain (%) of the five-model average (L152.3) over the largest Depth Pro 2 ('H+' in [1], published run, not on the list of eight), seven benchmarks, unknown camera, cut photos, photos equal within a set, sets equal; positi… |
| L152.8 | R | 11.2 [−1.2, 22.4] |  | Same as L152.7 (gain of the five-model average over the largest Depth Pro 2, unknown camera, cut photos, published runs, photos equal within set, sets equal) but on six benchmarks without DIODE; interval redraws places w… |
| L152.w2 | R | 6 |  | Count of the seven benchmarks for which the leave-one-set-out choice (lowest size error on the other six sets, unknown camera, published runs, from the list of eight) selected MetricAnything; the remaining one (DDAD) sel… |
| L160.1 | C | 46 |  | Number of ZEDD photos scored in Table 1. |
| L160.2 | C | 46 |  | Number of places (scenes) of ZEDD in Table 1; every photo is its own scene. |
| L160.3 | R | .291 |  | Size error (average /e/, ln units) of MetricAnything (our own run) on ZEDD, unknown camera, photos cut by the MoGe benchmark loader with the true camera; places (46 scenes, one photo each) equal. |
| L160.4 | R | .251 |  | Size error (average /e/, ln units) of the fixed average of four models (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L; equal weights on log depth, our own runs) on ZEDD, unknown camera, cut photos; places equ… |
| L160.5 | R | 13.6 [−2.3, 27.3] |  | Gain (%) = 100*(1 - E_avg4/E_MetricAnything) on ZEDD, unknown camera, cut photos, our runs; positive = less error. Interval: 95% bootstrap redrawing the 46 places (scenes). |
| L161.1 | C | 200 |  | Number of RELLIS-3D photos scored in Table 1. |
| L161.2 | C | 20 |  | Number of places of RELLIS-3D in Table 1 (blocks of time on one campus). |
| L161.3 | R | .171 |  | Size error (average /e/, ln units) of MetricAnything (our run) on RELLIS-3D, unknown camera, cut photos; photos equal within each of the 20 time blocks, blocks equal. |
| L161.4 | R | .136 |  | Size error (average /e/, ln units) of the fixed four-model average (equal weights on log depth; MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L; our runs) on RELLIS-3D, unknown camera, cut photos; photos equal … |
| L161.5 | R | 20.5 [9.8, 32.6] |  | Gain (%) of the four-model average over MetricAnything on RELLIS-3D, unknown camera, cut photos, places = 20 time blocks; positive = less error. Interval redraws the 20 blocks. |
| L162.1 | C | 92 |  | Number of FIORD photos (views cut from fisheye photos with their calibration) scored in Table 1. |
| L162.2 | C | 4 |  | Number of places (scenes) of FIORD in Table 1. |
| L162.3 | R | .127 |  | Size error (average /e/, ln units) of MetricAnything (our run) on FIORD, unknown camera, views cut from fisheye then passed through the MoGe loader; photos equal within each of the 4 scenes, scenes equal. |
| L162.4 | R | .105 |  | Size error (average /e/, ln units) of the fixed four-model average (equal weights on log depth; our runs) on FIORD, unknown camera, cut views; photos equal within scene, 4 scenes equal. |
| L162.5 | R | 17.7 [−13.5, 51.9] |  | Gain (%) of the four-model average over MetricAnything on FIORD, unknown camera, cut views, places = 4 scenes; positive = less error. Interval: 95% from redrawing the 4 scenes. |
| L163.1 | C | 338 |  | Total photos of the three later sets in Table 1 (ZEDD + RELLIS-3D + FIORD). |
| L163.2 | C | 70 |  | Total places of the three later sets in Table 1 (46 ZEDD scenes + 20 RELLIS-3D blocks + 4 FIORD scenes). |
| L163.3 | R | .196 |  | Size error (average /e/, ln units) of MetricAnything (our runs) over the three later sets, unknown camera, cut photos; photos equal within place, places within set, the three sets equal (mean of the three set values). |
| L163.4 | R | .164 |  | Size error (average /e/, ln units) of the fixed four-model average (equal weights on log depth) over the three later sets, unknown camera, cut photos; photos equal within place, places within set, sets equal. |
| L163.5 | R | 16.5 [5.2, 27.6] |  | Gain (%) = 100*(1 - E_avg4/E_MetricAnything), with each E the sets-equal mean over ZEDD, RELLIS-3D, FIORD (photos equal within place, places within set), unknown camera, photos cut by the MoGe loader with the true camera… |
| L167.4 | R | 14.8 [−.7, 29.3] |  | Gain (%) of the fixed four-model average over MetricAnything on ZEDD and FIORD only (RELLIS-3D left out), two sets equal, photos equal within place, places within set, unknown camera, cut photos, our runs; positive = les… |
| L167.5 | R | 19.3 [2.8, 36.2] |  | Gain (%) of the four-model average over MetricAnything on RELLIS-3D and FIORD only (ZEDD left out), two sets equal, same weighting/camera/feeding as Table 1; positive = less error. Interval redraws places within the two … |
| L167.w1 | R | 3 |  | Number of the three later sets (ZEDD, RELLIS-3D, FIORD) on which the relative depth error of the fixed four-model average, after rescaling predictions to the truth, was lower than that of MetricAnything (unknown camera, … |
| L169.5 | C | 215 |  | Number of TUM-Ref photos (one office) for which both cut and uncut runs exist. |
| L169.6 | R | 29.4 |  | Gain (%) of the four-model average (equal weights on log depth) over MetricAnything on the 215 TUM-Ref photos, unknown camera, our own runs on uncut photos (as the benchmark stores them); one place, so photos equal; posi… |
| L169.7 | R | 25.2 |  | Gain (%) of the four-model average over MetricAnything on the 215 TUM-Ref photos cut by the MoGe loader, unknown camera; photos equal; positive = less error; no interval. |
| L171.1 | R | .0265 |  | Constant (ln units) added to MetricAnything's log-depth predictions (all depths multiplied by exp(.0265), about 2.7% farther), fitted on the seven benchmarks (MetricAnything published runs, unknown camera, cut photos) an… |
| L171.2 | R | 15.6 [3.7, 26.5] |  | Gain (%) of the fixed four-model average (no constant) over MetricAnything with the constant .0265 added to its ln depth, on the three later sets (ZEDD, RELLIS-3D, FIORD), unknown camera, cut photos, our runs; photos equ… |
| L171.3 | R | 22.7 [17.3, 28.5] |  | Gain (%) of the four-model average, every member given the true focal length, over MetricAnything given the true focal length, on the three later sets, cut photos, our runs; Table 1 weighting (sets equal); positive = les… |
| L171.4 | R | 8.1 [−8.2, 21.1] |  | Gain (%) of the four-model average over UniK3D-L (our run), the lowest-error of the five models run on the three later sets, unknown camera, cut photos, Table 1 weighting (sets equal); positive = less error. Interval red… |
| L171.5 | R | 26.7 [16.7, 39.4] |  | With the true focal length given to all, the four-model average has 26.7% more size error than UniDepthV2-L alone on the three later sets, cut photos, our runs, Table 1 weighting. In gain convention: gain = -26.7% [-39.4… |
| L171.w1 | C | 5 |  | Number of models run on the three later sets (the four members MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L, plus MoGe-2; Depth Pro 2 not run). |
| L173.1 | C | 20 | L161.2 | Number of time blocks (places) of RELLIS-3D. |
| L173.2 | C | 5 |  | Number of distinct drives from which the 20 RELLIS-3D blocks come. |
| L173.3 | R | 23.5 [6.6, 43.7] |  | On RELLIS-3D only, unknown camera, cut photos, our runs: the four-model average has 23.5% more size error than its member UniK3D-L; places = 20 time blocks (photos equal within block). In gain convention: -23.5% [-43.7, … |
| L173.4 | R | 27.9 [7.8, 50.5] |  | On RELLIS-3D only, unknown camera, cut photos, our runs: the four-model average has 27.9% more size error than its member FoundationGeo-1.1; places = 20 time blocks. In gain convention: -27.9% [-50.5, -7.8]. Interval red… |
| L173.5 | R |  [−8.0, 68.3] |  | 95% interval for the 27.9% excess error of the four-model average over FoundationGeo-1.1 on RELLIS-3D (unknown camera, cut photos) when the 5 whole drives, not the 20 blocks, are redrawn. In gain convention [-68.3, 8.0]. |
| L173.7 | R | 16.5 [4.2, 28.4] |  | Table 1 all-sets gain of the four-model average over MetricAnything (sets equal, unknown camera, cut photos, our runs), with the 95% interval recomputed by redrawing the 5 whole RELLIS-3D drives instead of its 20 blocks … |
| L236.1 | C | 4 | L162.2 | Number of places (scenes) of FIORD in Table 4. |
| L237.1 | C | 46 | L160.2 | Number of places (scenes, one photo each) of ZEDD in Table 4. |
| L241.1 | C | 20 | L161.2 | Number of places of RELLIS-3D in Table 4: 20 blocks of time (from 5 drives). |
| L285.4 | R | .146 | L152.1 | Size error E of MoGe-2 (mean /e>, e = median ln(pred/true) per photo) on the seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER, unknown camera, loader-cut photos. Weighting as in section 5.1: photos equa… |
| L293.1 | R | 23.7 [12.8, 35.0] |  | Gain (%) of UniK3D-L over MoGe-2, both our own runs and both given the true focal length. Three later sets: ZEDD (46 places), RELLIS-3D (20 blocks of time), FIORD (4 scenes), with photos cut by the MoGe loader. Photos eq… |
| L293.2 | R | 37.5 [27.8, 46.5] |  | As L293.1 for UniDepthV2-L over MoGe-2: both true camera, our runs, cut photos, ZEDD + RELLIS-3D + FIORD, sets equal. |
| L293.3 | R | .234 |  | Mean /e/ of MoGe-2 (our own run, photos cut by the loader) on RELLIS-3D with unknown camera. Photos equal within each of the 20 places (blocks of time), places equal. Unit: ln units. |
| L293.4 | R | .479 |  | As L293.3 with the true focal length given to MoGe-2: mean /e/ on RELLIS-3D, our run, cut photos, places equal. Unit: ln units. |
| L293.5 | R | −17.2 [−46.1, 11.0] |  | Gain (%) of UniK3D-L over MoGe-2, both true camera, our own runs, cut photos, over ZEDD and FIORD only (two sets equal, places equal within set). The interval redraws places. |
| L293.6 | R | −2.4 [−28.5, 21.2] |  | As L293.5 for UniDepthV2-L over MoGe-2: both true camera, our runs, cut photos, ZEDD and FIORD equal. |
| L293.w1 | R | 0 |  | Number of the two models (UniK3D-L, UniDepthV2-L) whose true-camera gain over MoGe-2 on ZEDD and FIORD together (our runs, cut photos) has an interval entirely above 0: 0 ('neither is ahead'). |
| L293.w2 | R | 2 |  | Number of the two models (UniK3D-L, UniDepthV2-L) behind MoGe-2 on FIORD alone (4 scenes as places), both true camera, our runs, cut photos: 2 ('both are behind'), i.e. gain over MoGe-2 below 0. |
| L356.1 | C | 8 |  | Lower end (8 px) of the measured offset between photo and laser scan in four of FIORD's 92 views, found during preparation. |
| L356.2 | C | 10 |  | Upper end (10 px) of the measured photo-to-laser-scan offset in those four FIORD views. |
| L356.3 | C | 92 | L162.1 | Number of FIORD views (photos) in Table 1 = 92. |
| L356.4 | R | 16.5 [5.3, 27.6] |  | The Table 1 gain recomputed without the four misaligned FIORD views = 16.5% [5.3, 27.6]. Quantity: the gain (cut in average /e/, %, positive = less error) of the fixed average of four (MetricAnything, FoundationGeo-1.1, … |
| L356.w1 | C | 1 |  | Number of campuses from which RELLIS-3D and FIORD each come = one. |
| L356.w2 | C | 4 |  | Number of FIORD views in which photo and laser scan lay 8 to 10 px apart = four. |
| L356.w3 | C | 2 |  | Number of further FIORD views (not among the four misaligned ones) in which both readers saw the depth beside the things = two. One is a photo without a planted fault (Table S4 'wrong by both' = 1); the other has a plant… |
| L372.1 | R | 16.5 [5.2, 27.6] | L163.5 | Gain (cut in average /e/, %, positive = less error) of the fixed average of four models (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L; equal weights on log depth) over MetricAnything (named in advance). Sett… |
| L372.2 | R | 8.1 [−8.2, 21.1] | L171.4 | Gain of the same fixed average of four over UniK3D-L, the best single model of the five run on the Table 1 sets (four members and MoGe-2). Same setting and weighting as L372.1. Value 8.1 [-8.2, 21.1]. |
| L461.2 | R | .092 |  | Size error (mean /e/, ln units) of MoGe-2, published run of [1], true camera (focal length given; DIODE 1,321 px), loader-cut photos, seven benchmarks. Places within set, sets equal. |
| L461.3 | R | .132 |  | Size error (mean /e/, ln units) of MoGe-2 from our own run on whole photos as the MoGe benchmark stores them (S8 'Five models on whole photos'), unknown camera. Six benchmarks were run; DIODE keeps its published errors (… |
| L461.4 | R | .098 |  | As L461.3 (MoGe-2, own run on whole photos, DIODE published), with the true camera. Seven sets equal, places equal. |
| L461.5 | R | .134 |  | Size error (mean /e/, ln units) of MoGe-2, published run, unknown camera, loader-cut photos, six benchmarks without DIODE. Places within set, sets equal. |
| L461.6 | R | .085 |  | As L461.5 (MoGe-2, published, cut, six benchmarks without DIODE), with the true camera. |
| L461.7 | R | .183 |  | Size error (mean /e/, ln units) of MoGe-2 on DIODE alone, published run, unknown camera. Places are the 20 scans: photos equal within a scan, scans equal. |
| L461.8 | R | .135 |  | As L461.7 (MoGe-2, DIODE alone, published run, scans equal), with the true camera (1,321 px in both directions). |
| L461.9 | R | .234 | L293.3 | Size error (mean /e/, ln units) of MoGe-2 on RELLIS-3D, our own run on loader-cut photos, unknown camera. 200 photos in 20 places (blocks of time): photos equal within place, places equal. Marked [P]. |
| L461.10 | R | .479 | L293.4 | As L461.9 (MoGe-2 own run, RELLIS-3D, cut photos, 20 places equal), with the true camera. |
| L463.1 | R | 33.3 [27.2, 38.9] |  | Gain (%, positive = less error) over MoGe-2 of the plain average of the five models of 5.1 (MoGe-2, FoundationGeo-1.1, Depth Pro 2 L, UniDepthV2-L, UniK3D-L). Data: published runs of [1] on loader-cut photos, unknown cam… |
| L463.2 | R | 10.0 [.6, 17.4] |  | As L463.1 (average of five of 5.1 over MoGe-2, published runs, cut photos, seven benchmarks, photos equal within set, sets equal, NYUv2/DDAD/iBims-1 photos as places for intervals), but with the true camera for all model… |
| L463.3 | R | 5.9 [−5.8, 14.7] |  | As L463.2 (average of five over MoGe-2, true camera, published, cut photos, photos equal within set), on six benchmarks without DIODE, sets equal. |
| L463.4 | R | 34.4 [27.5, 41.2] |  | As L463.1 (average of five over MoGe-2, unknown camera, published, cut photos, photos equal within set), on six benchmarks without DIODE, sets equal. |
| L463.5 | R | 25.3 [9.1, 37.7] |  | Cut (%, positive = less error) in the size error of the average of four models (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L; equal weights on log depth) when they get the true focal length, compared with th… |
| L463.6 | R | 21.0 [15.0, 26.3] |  | As L463.5 (true camera vs unknown camera for the average of four, own runs on uncut photos), on ARKitScenes video. Photos equal within place, places equal; interval from redrawing places. |
| L463.7 | R | 11.2 [4.2, 18.4] |  | As L463.5 (true camera vs unknown camera for the average of four, own runs on uncut photos), on Argoverse 2. Places presumably drives, equal; interval from redrawing places. |
| L463.8 | R | 28.1 [11.4, 49.3] |  | Change in size error of the fixed average of four models (Table 1 average: MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L) when given the true camera, compared with unknown camera. Data: the three sets of Tabl… |
| L463.w1 | C | 10 |  | Number of ETH3D scenes in the uncut ETH3D subset used in S2 (and 5.6). |
| L512.1 | R | 10.0 | L463.2 | Gain (%) in mean /e/ of the plain average of five models over MoGe-2, with the true camera given to all (DIODE at 1,321 px). The five models are MoGe-2, FoundationGeo-1.1, Depth Pro 2 L, UniDepthV2-L and UniK3D-L, all pu… |
| L590.7 | C | 215 | L169.5 | Number of TUM-Ref photos (one office) published with [1] and used for the run comparisons. |
| L592.4 | R | 29.4 | L169.6 | TUM-Ref, 215 uncut stored photos, unknown camera, our runs: gain in size error of the average of four (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L, equal weights on log depth) over MetricAnything = 100·(1 −… |
| L592.5 | R | 25.2 | L169.7 | TUM-Ref, 215 loader-cut photos, unknown camera: gain in size error of the average of four (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L, equal weights on log depth) over MetricAnything = 100·(1 − mean/e/_avg… |
| L647.6 | R | .132 | L461.3 | Size error A of MoGe-2 (our run), unknown camera, whole photos (X22; DIODE published), seven benchmarks. Mean of /e/ with photos within a place, places within a set and sets equal. ln units. |
| L647.8 | R | .098 | L461.4 | Size error A of MoGe-2, true camera, whole photos (X22 run; DIODE published), seven benchmarks, places equal within set, sets equal. ln units. |
| L647.9 | R | .092 | L461.2 | Size error A of the published MoGe-2, true camera, cut photos, seven benchmarks, places equal within set, sets equal. ln units. |

### G07_network (89 rows)

| id | kind | printed | dup of | description |
|---|---|---|---|---|
| L16.5 | R | 4.2 [.6, 8.5] | L261.7 | Gain (%) over the published MoGe-2 run of MoGe-2 plus a constant that, for each benchmark, is fitted on the other six benchmarks (leave-one-benchmark-out). Unknown camera, cut photos, seven benchmarks, photos equal withi… |
| L261.1 | R | .0407 |  | Value of the single constant k, in ln units, that is added to ln of every MoGe-2 depth prediction. That is the same as multiplying d-hat by exp(k), so every per-photo size error e = median_p ln(d-hat/d) becomes e + k. Th… |
| L261.2 | A | 4 |  | exp(.0407) - 1 = 0.0415. Adding .0407 in ln units multiplies every predicted depth by about 1.0415, i.e. moves it about 4% farther. The printed '4%' is rounded. Unit: %. |
| L261.3 | C | 165 |  | Number of places, outside the seven benchmarks, on which the constant .0407 was fitted. The same places were used to stop the training of the trained size network early. |
| L261.4 | R | 7.6 [5.0, 10.4] |  | Gain of MoGe-2 plus the constant .0407 over plain MoGe-2. Gain = percent cut in average /e/; positive = less error. Every per-photo e of MoGe-2 is shifted by +.0407. Uses OUR OWN run of MoGe-2: section 5.4 default, per t… |
| L261.5 | R | −8.6 | L485.3 | Gain of MoGe-2 plus .0407 over plain MoGe-2 on ETH3D alone. Our own MoGe-2 run, camera unknown, cut photos. Photos equal within place, places equal. Negative = the constant raises the error. Unit: %. |
| L261.6 | R | 19.7 | L485.2 | Gain of MoGe-2 plus .0407 over plain MoGe-2 on KITTI alone. Our own MoGe-2 run, camera unknown, cut photos. Photos equal within place, places equal. Positive = less error. Unit: %. |
| L261.7 | R | 4.2 [.6, 8.5] |  | Leave-one-benchmark-out constant on the PUBLISHED run of MoGe-2 (the run of [1]), camera unknown, cut photos. For each of the seven benchmarks, a constant is fitted on MoGe-2's errors on the other six benchmarks and adde… |
| L261.8 | R | .0407 | L261.1 | The constant .0407, restated (see L261.1). |
| L261.10 | R | 2.5 [−1.5, 6.3] |  | Same leave-one-benchmark-out constant as L261.7, but on the six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER). For each held-out set the constant is fitted on the other five. Reported value: gain … |
| L261.11 | R | .0407 | L261.1 | The constant .0407, restated (see L261.1). |
| L261.12 | R | 7.1 [4.0, 10.4] |  | Gain of MoGe-2 plus .0407 over plain MoGe-2 on the six benchmarks without DIODE (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER). Camera unknown, cut photos. Sets equal, places equal within set, photos equal within place. In… |
| L261.13 | R | .0407 | L261.1 | The constant .0407, restated (see L261.1). |
| L261.w1 | R | 4 |  | Number of benchmarks other than DIODE, among the seven, that 'carry' the gain of the leave-one-out-fitted constant. Leaving any one of them out makes that gain not shown: the constant is fitted on the other remaining ben… |
| L263.1 | C | 2,295 | L316.1 | Number of training places of the larger trained size network: a copy of MoGe-2's encoder that sets only the overall size while the shape network stays frozen. The places come from seven data families. |
| L263.4 | R | 5 | L473.3 | Number of the six counted training families at whose held-out (check) places the trained size network has a lower average /e/ than MoGe-2. Families: ARKitScenes, Argoverse 2, Hypersim, MetricScenes, PanoInfinigen, Tartan… |
| L263.6 | R | 11.1 [7.3, 14.9] | L474.3 | Gain of the trained size network over our own run of MoGe-2 (normal setting) on the seven benchmarks. Camera unknown, photos cut with the true camera / prepared like the training photos. Photos equal within place, places… |
| L263.7 | R | 3.8 [−1.3, 8.4] | L475.2 | Gain of the trained size network over our own MoGe-2 run plus .0407 on the seven benchmarks: 100*(1 - A(net)/A(MoGe-2+.0407)). Camera unknown, cut photos, standard weighting (photos within place, places within set, sets … |
| L263.w1 | C | 7 |  | Number of data families in the training data of the trained size network. S3: ARKitScenes, Argoverse 2, Hypersim, MetricScenes, PanoInfinigen, TartanAir V2, plus CARLA. |
| L263.w3 | R | 2 |  | Number of the three pass conditions of the trained size network's test (Table S1) that were met. The conditions: (1) better than MoGe-2 at held-out places of at least 5 of 6 training families; (2) at least 8% gain on the… |
| L265.1 | R | 3.4 [−.9, 7.4] |  | Gain of the trained size network over our own run of MoGe-2 on the six benchmarks without KITTI (NYUv2, ETH3D, iBims-1, DDAD, DIODE, HAMMER). Camera unknown, cut photos. Sets equal, places within set, photos within place… |
| L265.2 | R | 4.6 | L485.9 | Gain of our own MoGe-2 run plus .0407 over plain MoGe-2 on the six benchmarks without KITTI. Camera unknown, cut photos, standard weighting. Positive = less error. Unit: %. |
| L265.3 | R | −1.2 [−7.0, 3.8] |  | Gain of the trained size network over our own MoGe-2 run plus .0407 on the six benchmarks without KITTI: 100*(1 - A(net)/A(MoGe-2+.0407)). Camera unknown, cut photos, standard weighting. Interval: 95%, from redrawing pla… |
| L265.4 | R | 28.4 [20.8, 35.5] | L493.1 | Gain of the trained size network over MoGe-2 (our own run) on ZEDD, one of the three later sets of Table 1 ([P] mark). Camera unknown, photos cut by the MoGe loader. Photos equal within place, places equal. Interval: 95%… |
| L265.5 | R | −18.6 [−30.2, −.7] | L493.3 | Gain of the trained size network over MoGe-2 (our own run) on FIORD, one of the three later sets ([P]). Camera unknown, cut photos. Photos equal within place, places equal. Interval: 95%, from redrawing places. Negative … |
| L265.6 | R | 8.4 | L475.2 | Upper end of the 95% place-redraw interval of the trained network's gain over our own MoGe-2 run plus .0407 on the seven benchmarks (3.8 [−1.3, 8.4]). Unit: %. |
| L265.w1 | A | 2/3 |  | Ratio of the constant's gain to the trained network's gain over MoGe-2 on the seven benchmarks: constant 7.6% (L261.4 / L485.8), network 11.1% (L263.6). 7.6/11.1 = .68, about two thirds. |
| L265.w2 | C | 2 |  | Number of known leaks between the training data and the held-out data of the trained size network. Per S3: posters shared between homes in ARKitScenes, and 23 of 40 held-out Argoverse 2 drives within 30 m of a training f… |
| L267.w1 | C | 3 |  | Number of other sources of size that were tested and failed their first check (Table 7): a person or door painted in by an image editor; a language-model comparison of two photos; real objects with sizes from a language … |
| L285.6 | R | 7.6 | L485.8 | Gain of OUR OWN run of MoGe-2 with .0407 added to every ln predicted depth over our own plain MoGe-2 run, unknown camera, loader-cut photos. Seven benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. Photos equa… |
| L294.7 | R | −8.1 | L485.1 | Gain (%) of MoGe-2+.0407 over MoGe-2 on NYUv2, photos cut by the loader, unknown camera, using our own MoGe-2 run (the run of section 5.4 and Table S2). |
| L294.8 | R | −8.6 | L485.3 | Gain (%) of MoGe-2+.0407 over MoGe-2 on ETH3D, photos cut by the loader, unknown camera, our own MoGe-2 run. |
| L315.1 | C | 849 |  | Number of training places of the small size network = 849. |
| L315.2 | R | 40.1 [22.6, 58.1] |  | The small size network (trained on 849 places) against MoGe-2. Printed as '40.1% worse' = gain -40.1% in average /e/ (positive-gain convention reversed). The 95% interval [22.6, 58.1] is in the 'worse' sign and comes fro… |
| L315.3 | R | 20.2 |  | The same comparison without DIODE (six benchmarks, sets equal): the small size network is 20.2% worse than MoGe-2 (gain -20.2%). No interval was computed. |
| L316.1 | C | 2,295 |  | Number of training places of the larger size network = 2,295 (from seven data families). |
| L316.w1 | R | 1 |  | Number of the three pre-set conditions of the larger size network's test that it failed = 1. This is the third condition: a gain over MoGe-2 plus one constant with a 95% interval above 0, for two versions of the constant… |
| L473.3 | R | 5 |  | Count of the six counted training families (ARKitScenes, Argoverse 2, Hypersim, MetricScenes, PanoInfinigen, TartanAir V2; CARLA excluded) where the trained size network has lower size error than MoGe-2 at the held-out (… |
| L473.4 | C | 6 |  | Number of training families counted in the test (the six named in S3; the seventh, CARLA, has one check place and is not counted). |
| L474.3 | R | 11.1 [7.3, 14.9] |  | Gain (%, positive = less error) of the trained size network over MoGe-2 (our own run at its normal setting, per the 5.4 convention) on the seven benchmarks, unknown camera. Photos equal within place, places within set, s… |
| L475.2 | R | 3.8 [−1.3, 8.4] |  | Gain (%) of the trained size network over MoGe-2 plus the constant .0407 (MoGe-2's e + .0407 per photo, our own MoGe-2 run), seven benchmarks, unknown camera, places within set and sets equal. 95% interval from redrawing… |
| L475.3 | R | 3.3 [−2.0, 8.1] |  | As L475.2, but over MoGe-2 plus the second constant .0469 (e + .0469). |
| L478.1 | R | .0407 | L261.1 | A single additive ln-depth constant for MoGe-2 (e becomes e + .0407; about 4% farther). It was fitted on MoGe-2 errors stored at a reduced setting, at the 165 places outside the seven benchmarks used for early stopping o… |
| L478.2 | R | .0469 |  | Second version of the constant: fitted like .0407, but on MoGe-2 errors stored at its normal setting, with ARKitScenes and Argoverse 2 filled in 'by an estimate'. |
| L478.3 | C | 1.4 |  | Share (%) of the trained network's training samples that have the input shape used for KITTI, DDAD and HAMMER. |
| L478.4 | C | 7 |  | Lower end of the share (%) of views left out of the held-out places in three families: the views on which MoGe-2 is worst. |
| L478.5 | C | 11 |  | Upper end of the share (%) of views (those where MoGe-2 is worst) left out of the held-out places in three families. |
| L478.9 | R | 41.9 [18.2, 75.3] |  | Change in size error of the trained size network relative to MoGe-2 (reduced setting) at the held-out places of Hypersim, unknown camera, places equal. Printed as % WORSE, so the gain is −41.9 with interval [−75.3, −18.2… |
| L478.11 | R | 8.2 [−5.2, 19.3] |  | Gain (%, positive = less error) of the trained size network over MoGe-2 (reduced setting) at the held-out places of ARKitScenes, unknown camera, places equal. 95% interval from redrawing places. |
| L478.12 | C | 23 |  | Number of held-out Argoverse 2 drives that come within 30 m of a training frame (a known leak). |
| L478.13 | C | 40 |  | Number of held-out Argoverse 2 drives. |
| L478.15 | R | 5 |  | As L473.3 (count of the six families where the network beats MoGe-2 at held-out places by point value), after removing the two leaks: ARKitScenes homes that share posters, and the 23 Argoverse 2 held-out drives within 30… |
| L478.16 | C | 6, | L473.4 | Number of training families counted (denominator of '5 of 6'). |
| L478.17 | R | 1.9 [−11.3, 13.3] |  | Gain (%) of the trained size network over MoGe-2 (reduced setting) at the held-out places of ARKitScenes, after removing homes that share posters with training homes. Unknown camera, places equal. 95% interval from redra… |
| L478.w1 | C | 1 |  | Number of check (held-out) places of the seventh family, CARLA. |
| L478.w2 | C | 3 |  | Number of training families whose held-out places leave out the views on which MoGe-2 is worst. |
| L478.w3 | C | 0 |  | Number of views left out on the seven benchmarks ('the benchmarks leave out none'). |
| L478.w4 | C | 2 |  | Number of known leaks between training and held-out data: shared posters in ARKitScenes, and Argoverse 2 drives near training frames. |
| L484.1 | R | −21.7 |  | Gain (%, positive = less error) of the trained size network over MoGe-2 (our own run, normal setting) on NYUv2, unknown camera. Places are blocks of 8 photo numbers; photos equal within place, places equal. Point value o… |
| L484.2 | R | 41.6 |  | As L484.1 (trained network over own-run MoGe-2, unknown camera, places equal), on KITTI. |
| L484.3 | R | −9.4 |  | As L484.1, on ETH3D (10 places). |
| L484.4 | R | 13.8 |  | As L484.1, on iBims-1 (each photo is its own place). |
| L484.5 | R | 5.6 |  | As L484.1, on DDAD (places are blocks of 80 frame numbers). |
| L484.6 | R | 15.4 |  | As L484.1, on DIODE (places are the 20 scans). |
| L484.7 | R | −2.0 |  | As L484.1, on HAMMER (7 places). |
| L484.8 | R | 11.1 | L474.3 | Gain (%) of the trained network over own-run MoGe-2 on all seven benchmarks, unknown camera. Sets equal, places equal within set: 1 − (mean over sets of the network's set error)/(mean over sets of MoGe-2's set error). |
| L484.9 | R | 3.4 |  | As L484.8 (trained network over own-run MoGe-2, unknown camera, sets equal), on the six benchmarks without KITTI. |
| L485.1 | R | −8.1 |  | Gain (%, positive = less error) of MoGe-2 plus the constant .0407 (e + .0407) over MoGe-2 (our own run, normal setting) on NYUv2, unknown camera, loader-cut photos. Places (blocks of 8 photo numbers) equal. Point value o… |
| L485.2 | R | 19.7 |  | As L485.1 (constant .0407 over own-run MoGe-2, unknown camera, cut photos), on KITTI. |
| L485.3 | R | −8.6 |  | As L485.1, on ETH3D. |
| L485.4 | R | 12.3 |  | As L485.1, on iBims-1. |
| L485.5 | R | −.4 |  | As L485.1, on DDAD. |
| L485.6 | R | 11.4 |  | As L485.1, on DIODE. |
| L485.7 | R | 6.3 |  | As L485.1, on HAMMER. |
| L485.8 | R | 7.6 |  | Gain (%) of MoGe-2 plus .0407 over own-run MoGe-2, all seven benchmarks, unknown camera, cut photos. Sets equal, places equal within set. |
| L485.9 | R | 4.6 |  | As L485.8 (constant .0407 over own-run MoGe-2, unknown camera), on the six benchmarks without KITTI. |
| L493.1 | R | 28.4 [20.8, 35.5] |  | Gain (%, positive = less error) of the trained size network over MoGe-2 (our own run on loader-cut photos) on ZEDD, unknown camera. 46 places, each photo its own scene; places equal. 95% interval from redrawing places. M… |
| L493.2 | R | 2.4 [−6.8, 11.3] |  | As L493.1 (trained network over own-run MoGe-2, unknown camera), on RELLIS-3D (20 places, blocks of time). |
| L493.3 | R | −18.6 [−30.2, −.7] |  | As L493.1, on FIORD (4 places/scenes). |
| L494.1 | R | 22.1 [13.3, 29.8] |  | Gain (%) of the trained size network over MoGe-2 plus .0407 (e + .0407; own-run MoGe-2, cut photos) on ZEDD, unknown camera, places equal. 95% interval from redrawing places. |
| L494.2 | R | −17.9 [−28.2, −8.0] |  | As L494.1 (network over MoGe-2 + .0407), on RELLIS-3D (20 places). |
| L494.3 | R | −38.5 [−76.1, −.9] |  | As L494.1 (network over MoGe-2 + .0407), on FIORD (4 places). |
| L495.1 | R | 8.1 [6.1, 10.3] |  | Gain (%) of MoGe-2 plus the constant .0407 over MoGe-2 (own run, loader-cut photos) on ZEDD, unknown camera, places equal. 95% interval from redrawing places. |
| L495.2 | R | 17.2 [15.6, 19.1] |  | As L495.1 (constant .0407 over own-run MoGe-2), on RELLIS-3D (20 places). |
| L495.3 | R | 14.3 [−12.3, 28.9] |  | As L495.1 (constant .0407 over own-run MoGe-2), on FIORD (4 places). |
| L499.3 | R | .48 |  | Slope from regressing the correction the trained network made (its ln size change relative to MoGe-2, e_net − e_MoGe2) on the correction MoGe-2 needed (−e_MoGe2), inside data sets (set means removed). Data: held-out plac… |
| L499.4 | R | .11 |  | As L499.3 (within-set slope of the network's correction on the needed correction), on the seven benchmarks, with MoGe-2 at its normal setting. |
| L500.1 | R | 8.5 [4.6, 12.5] |  | Gain (%) over MoGe-2 (own run, cut photos, unknown camera) on the seven benchmarks of the single additive ln constant that is best in hindsight. The constant is fitted on the seven benchmarks themselves to minimise the g… |
| L522.1 | R | .0407 | L261.1 | The single constant (ln units) added to every predicted ln depth of MoGe-2. It was fitted on 165 places outside the seven benchmarks: the places used to stop the training of the size network early, with photos cut around… |

### G08a_tableS7 (71 rows)

| id | kind | printed | dup of | description |
|---|---|---|---|---|
| L16.7 | R | 6.7 [4.0, 9.7] | L627.2 | Same quantity as L16.6, on whole photos: our own runs of MoGe-2 (unknown camera and true camera) on photos as the MoGe benchmark stores them, with no loader turn or cut, on six benchmarks. DIODE keeps its published error… |
| L297.1 | R | 6.7 [4.0, 9.7] | L627.2 | Harm (%) of adding .0407 to MoGe-2 with the true camera on whole photos, printed as a positive harm, i.e. the negative of the gain of MoGe-2+.0407 over MoGe-2 (both true camera). Seven sets: whole photos of NYUv2, KITTI,… |
| L298.1 | R | 14.9 [9.5, 20.2] | L633.2 | Gain (%) of MetricAnything over MoGe-2, unknown camera, whole photos (our runs on six benchmarks, DIODE published), seven sets, places then sets equal. |
| L298.2 | R | 7.7 [2.9, 12.4] | L637.2 | Gain (%) of MetricAnything over MoGe-2 plus .0407, unknown camera, whole photos, seven sets (DIODE published). |
| L298.5 | R | 4.2 [−6.8, 13.7] | L635.2 | Gain (%) of FoundationGeo-1.1 over MoGe-2, unknown camera, whole photos, seven sets (DIODE published). |
| L298.6 | R | −7.1 [−9.6, −4.8] | L635.4 | Change in points of FoundationGeo-1.1's unknown-camera gain over MoGe-2: whole-photo gain minus cut-photo gain, seven sets. The interval comes from paired redraws of places. |
| L298.8 | R | 9.5 [−.0, 18.1] | L634.2 | Gain (%) of UniK3D-L over MoGe-2, unknown camera, whole photos, seven sets (DIODE published). |
| L298.11 | R | −2.3 [−5.0, .2] | L634.4 | Change in points of UniK3D-L's unknown-camera gain over MoGe-2, whole minus cut, seven sets. The interval comes from paired redraws of places. |
| L298.14 | R | −19.6 [−32.6, −8.1] | L636.2 | Gain (%) of UniDepthV2-L over MoGe-2, unknown camera, whole photos, seven sets (DIODE published). |
| L298.15 | R | −10.6 [−23.6, 1.2] | L636.3 | Gain (%) of UniDepthV2-L over MoGe-2, unknown camera, whole photos, six sets without DIODE. |
| L300.8 | R | −7.7 | L636.4 | Change in points of UniDepthV2-L's unknown-camera gain over MoGe-2, whole minus cut, all seven sets. |
| L353.2 | R | 6.7 | L627.2 | The same harm of the constant .0407 with the true camera on WHOLE photos: 6.7% (Table S7: -6.7 [-9.7, -4.0]). Whole photos are our runs of MoGe-2 on photos as the MoGe benchmark stores them, six benchmarks rerun; DIODE k… |
| L623.1 | A | ≤ .7 |  | Largest absolute difference, in percentage points, between an interval end in the 'Cut (published)' column of Table S7 and the matching interval end in Table 5 (Table 5 columns 'Unknown camera, over MoGe-2', 'Unknown cam… |
| L623.w1 | C | 7 |  | Number of benchmarks averaged (sets equal) in every Table S7 column except 'Whole, without DIODE': NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER. The without-DIODE column uses the six others. |
| L627.1 | R | −15.3 [−19.6, −11.7] |  | Gain in size error, %: 100·(1 − A_X/A_ref). A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, where e = median over measured pixels of ln… |
| L627.2 | R | −6.7 [−9.7, −4.0] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = MoGe-2 +… |
| L627.3 | R | −6.4 [−9.9, −3.4] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over 6 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; DIODE left out; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = MoG… |
| L627.4 | R | 8.5 [6.7, 10.8] |  | Change in gain from feeding, in percentage points: gain of MoGe-2 + .0407 over MoGe-2 with the TRUE camera on WHOLE photos (our X22 runs; DIODE keeps its published errors; 7 sets equal, places equal) minus the same gain … |
| L628.1 | R | −12.0 [−19.7, −5.7] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = MetricAn… |
| L628.2 | R | −12.1 [−18.6, −6.7] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = MetricAn… |
| L628.3 | R | −15.4 [−24.0, −8.7] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over 6 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; no DIODE; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = MetricAny… |
| L628.4 | R | −.1 [−2.4, 2.6] |  | Percentage points: gain of MetricAnything over MoGe-2 with the TRUE camera on WHOLE photos (our X22 runs; DIODE published; 7 sets equal, places equal) minus the same gain on CUT photos (published errors of [1], 7 sets). … |
| L629.1 | R | −2.4 [−19.2, 11.0] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = UniK3D-L… |
| L629.2 | R | 8.2 [−5.2, 19.3] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = UniK3D-L… |
| L629.3 | R | 8.2 [−8.2, 21.4] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over 6 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; no DIODE; sets equal) of the place mean of the photo mean of /e/. X = UniK3D-L; ref = MoGe-2, both our X2… |
| L629.4 | R | 10.7 [6.5, 15.4] |  | Percentage points: gain of UniK3D-L over MoGe-2 with the TRUE camera on WHOLE photos (our X22 runs; DIODE published; 7 sets equal, places equal) minus the same gain on CUT photos (published errors of [1], 7 sets). Interv… |
| L630.1 | R | −15.0 [−31.3, −2.4] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = Foundati… |
| L630.2 | R | −4.3 [−18.0, 6.9] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = Foundati… |
| L630.3 | R | −4.6 [−21.4, 9.1] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over 6 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; no DIODE; sets equal) of the place mean of the photo mean of /e/. X = FoundationGeo-1.1; ref = MoGe-2, bo… |
| L630.4 | R | 10.8 [7.3, 15.2] |  | Percentage points: gain of FoundationGeo-1.1 over MoGe-2 with the TRUE camera on WHOLE photos (our X22 runs; DIODE published; 7 sets equal, places equal) minus the same gain on CUT photos (published errors of [1], 7 sets… |
| L631.1 | R | −33.9 [−54.1, −17.8] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = UniDepth… |
| L631.2 | R | −28.1 [−45.7, −13.9] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = UniDepth… |
| L631.3 | R | −18.1 [−34.2, −5.6] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over 6 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; no DIODE; sets equal) of the place mean of the photo mean of /e/. X = UniDepthV2-L; ref = MoGe-2, both ou… |
| L631.4 | R | 5.8 [2.2, 10.3] |  | Percentage points: gain of UniDepthV2-L over MoGe-2 with the TRUE camera on WHOLE photos (our X22 runs; DIODE published; 7 sets equal, places equal) minus the same gain on CUT photos (published errors of [1], 7 sets). In… |
| L632.1 | R | 7.9 [5.2, 10.7] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = publishe… |
| L632.2 | R | 7.8 [4.9, 10.8] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = MoGe-2 +… |
| L632.3 | R | 6.9 [3.5, 10.6] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over 6 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; no DIODE; sets equal) of the place mean of the photo mean of /e/. X = MoGe-2 + .0407; ref = MoGe-2, our X… |
| L632.4 | R | −.1 [−.8, .5] |  | Percentage points: gain of MoGe-2 + .0407 over MoGe-2 with the UNKNOWN camera on WHOLE photos (our X22 run; DIODE published; 7 sets equal, places equal) minus the same gain on CUT photos (published errors of [1], 7 sets)… |
| L633.1 | R | 20.6 [14.6, 26.4] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = MetricAn… |
| L633.2 | R | 14.9 [9.5, 20.2] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = MetricAn… |
| L633.3 | R | 15.4 [9.0, 22.1] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over 6 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; no DIODE; sets equal) of the place mean of the photo mean of /e/. X = MetricAnything; ref = MoGe-2, both … |
| L633.4 | R | −5.6 [−6.9, −4.4] |  | Percentage points: gain of MetricAnything over MoGe-2 with the UNKNOWN camera on WHOLE photos (our X22 runs; DIODE published; 7 sets equal, places equal) minus the same gain on CUT photos (published errors of [1], 7 sets… |
| L634.1 | R | 11.9 [1.9, 20.8] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = UniK3D-L… |
| L634.2 | R | 9.5 [−.0, 18.1] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = UniK3D-L… |
| L634.3 | R | 8.6 [−2.7, 18.7] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over 6 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; no DIODE; sets equal) of the place mean of the photo mean of /e/. X = UniK3D-L; ref = MoGe-2, both our X2… |
| L634.4 | R | −2.3 [−5.0, .2] |  | Percentage points: gain of UniK3D-L over MoGe-2 with the UNKNOWN camera on WHOLE photos (our X22 runs; DIODE published; 7 sets equal, places equal) minus the same gain on CUT photos (published errors of [1], 7 sets). Int… |
| L635.1 | R | 11.3 [1.2, 20.1] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = Foundati… |
| L635.2 | R | 4.2 [−6.8, 13.7] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = Foundati… |
| L635.3 | R | 7.5 [−5.2, 18.1] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over 6 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; no DIODE; sets equal) of the place mean of the photo mean of /e/. X = FoundationGeo-1.1; ref = MoGe-2, bo… |
| L635.4 | R | −7.1 [−9.6, −4.8] |  | Percentage points: gain of FoundationGeo-1.1 over MoGe-2 with the UNKNOWN camera on WHOLE photos (our X22 runs; DIODE published; 7 sets equal, places equal) minus the same gain on CUT photos (published errors of [1], 7 s… |
| L636.1 | R | −11.9 [−24.2, −.9] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = UniDepth… |
| L636.2 | R | −19.6 [−32.6, −8.1] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = UniDepth… |
| L636.3 | R | −10.6 [−23.6, 1.2] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over 6 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; no DIODE; sets equal) of the place mean of the photo mean of /e/. X = UniDepthV2-L; ref = MoGe-2, both ou… |
| L636.4 | R | −7.7 [−10.5, −4.9] |  | Percentage points: gain of UniDepthV2-L over MoGe-2 with the UNKNOWN camera on WHOLE photos (our X22 runs; DIODE published; 7 sets equal, places equal) minus the same gain on CUT photos (published errors of [1], 7 sets).… |
| L637.1 | R | 13.8 [8.4, 19.0] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = MetricAn… |
| L637.2 | R | 7.7 [2.9, 12.4] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = MetricAn… |
| L637.3 | R | 9.2 [3.3, 15.0] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over 6 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; no DIODE; sets equal) of the place mean of the photo mean of /e/. X = MetricAnything; ref = MoGe-2 + .040… |
| L637.4 | R | −6.0 [−7.6, −4.5] |  | Percentage points: gain of MetricAnything over MoGe-2 + .0407 with the UNKNOWN camera on WHOLE photos (our X22 runs; DIODE published; 7 sets equal, places equal) minus the same gain on CUT photos (published errors of [1]… |
| L638.1 | R | 4.3 [−6.2, 13.6] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = UniK3D-L… |
| L638.2 | R | 1.9 [−8.6, 10.8] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = UniK3D-L… |
| L638.3 | R | 1.8 [−10.4, 12.0] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over 6 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; no DIODE; sets equal) of the place mean of the photo mean of /e/. X = UniK3D-L; ref = MoGe-2 + .0407, bot… |
| L638.4 | R | −2.4 [−5.6, .5] |  | Percentage points: gain of UniK3D-L over MoGe-2 + .0407 with the UNKNOWN camera on WHOLE photos (our X22 runs; DIODE published; 7 sets equal, places equal) minus the same gain on CUT photos (published errors of [1], 7 se… |
| L639.1 | R | 3.7 [−8.0, 13.5] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = Foundati… |
| L639.2 | R | −3.9 [−16.6, 6.8] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = Foundati… |
| L639.3 | R | .7 [−14.0, 12.5] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over 6 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; no DIODE; sets equal) of the place mean of the photo mean of /e/. X = FoundationGeo-1.1; ref = MoGe-2 + .… |
| L639.4 | R | −7.6 [−10.4, −5.0] |  | Percentage points: gain of FoundationGeo-1.1 over MoGe-2 + .0407 with the UNKNOWN camera on WHOLE photos (our X22 runs; DIODE published; 7 sets equal, places equal) minus the same gain on CUT photos (published errors of … |
| L640.1 | R | −21.5 [−34.8, −10.0] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = UniDepth… |
| L640.2 | R | −29.6 [−44.2, −17.4] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over the 7 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER; sets equal) of the place mean of the photo mean of /e/, e = median ln(pred/true). X = UniDepth… |
| L640.3 | R | −18.7 [−32.9, −6.8] |  | Gain in size error, %: 100·(1 − A_X/A_ref), with A = mean over 6 sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; no DIODE; sets equal) of the place mean of the photo mean of /e/. X = UniDepthV2-L; ref = MoGe-2 + .0407,… |
| L640.4 | R | −8.2 [−11.4, −5.0] |  | Percentage points: gain of UniDepthV2-L over MoGe-2 + .0407 with the UNKNOWN camera on WHOLE photos (our X22 runs; DIODE published; 7 sets equal, places equal) minus the same gain on CUT photos (published errors of [1], … |
| L645.6 | R | 7.8 | L632.2 | Gain, in %, of MoGe-2 plus .0407 over MoGe-2, unknown camera, whole photos (X22 run; DIODE published), seven benchmarks. Places count equally within a set, sets equally. |

### G08b_s8_whole_text (102 rows)

| id | kind | printed | dup of | description |
|---|---|---|---|---|
| L16.8 | R | 1 |  | Count, among the three leading runs that we reran on whole photos (MetricAnything, UniK3D-L, FoundationGeo-1.1), of those whose gain over our own whole-photo run of MoGe-2 has a 95% interval above 0. Unknown camera; seve… |
| L16.9 | C | 3 |  | Number of the five runs ahead of MoGe-2 on cut photos (L16.1) that we ran again on whole photos: MetricAnything, UniK3D-L and FoundationGeo-1.1. The largest Depth Pro 2 and Depth Pro 2 L were not rerun; UniDepthV2-L was … |
| L16.13 | R | .46 | L245.4 | Smallest place part c_place among the five benchmarks where its 95% interval is above 0 (NYUv2, KITTI, iBims-1, DDAD, HAMMER), unknown camera, over both feedings: cut photos with published runs (Table 4) and whole photos… |
| L16.14 | R | .78 | L245.5 | Largest place part c_place (same definition, lines, benchmarks and feedings as L16.13), unknown camera: HAMMER on whole photos, .78 [.12, .94] (exact interval over all draws of its 7 places). |
| L16.w3 | R | 1 |  | Number of single benchmarks on which the whole-photo harm of the constant with the true camera (L16.7) hangs. With HAMMER left out (six sets, same weighting), the 95% place-redrawn interval of the harm includes 0: 1.9% [… |
| L38.w4 | C | 3 | L16.9 | Number of the five leading runs that we ran again on whole photos (MetricAnything, UniK3D-L, FoundationGeo-1.1). Count. |
| L38.w6 | R | 0 | L299.w1 | Count of the rerun runs that are ahead of our whole-photo MoGe-2 run with a 95% place-redrawn interval above 0, both with the true camera. Seven sets (six rerun, DIODE published); standard weighting. Table S7, 'Whole' co… |
| L245.4 | R | .46 | L649.4 | Smallest of the five c_place point values that are shown (95% interval above 0) on whole, uncut photos. Source: our own run of MoGe-2, MetricAnything, UniDepthV2-L and UniK3D-L on the photos as the MoGe benchmark stores … |
| L245.5 | R | .78 | L649.5 | Largest of the five c_place point values shown on whole, uncut photos (own run, unknown camera, lines and places as in Table 4). The maximum is HAMMER (7 places): .78 [.12, .94], interval by exact enumeration of all draw… |
| L296.1 | C | 14 |  | Number of the 18 published runs of section 5.5 not run again on whole photos: 18 − 4 rerun (MetricAnything, FoundationGeo-1.1, UniK3D-L, UniDepthV2-L) = 14. The largest Depth Pro 2 is among the 14. |
| L296.w1 | C | 5 |  | Number of Table 5's models for which our own runs on the loader's cut photos reproduce the published errors, showing the cut feeding: 5 (MoGe-2, MetricAnything, FoundationGeo-1.1, UniK3D-L, UniDepthV2-L). S8 gives the re… |
| L296.w2 | C | 6 |  | Number of benchmarks on whose whole (stored) photos the five models were run again: 6 (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER; DIODE was not run again because the loader changes nothing there). |
| L297.3 | R | 1.9 [−1.7, 5.4] |  | Harm (%) = −gain of MoGe-2+.0407 over MoGe-2, both true camera, on whole photos with HAMMER left out. Six sets equal: NYUv2, KITTI, ETH3D, iBims-1 and DDAD whole photos (our runs), plus DIODE with published errors. Place… |
| L298.3 | R | 1.5 [−4.5, 7.0] |  | Gain (%) of MetricAnything over MoGe-2 plus .0407, unknown camera, whole photos, with DDAD left out. Six sets equal: NYUv2, KITTI, ETH3D, iBims-1 and HAMMER whole photos (our runs), plus DIODE published errors. Places eq… |
| L298.4 | R | 5.0 [−.1, 9.9] |  | As L298.3 (MetricAnything over MoGe-2+.0407, unknown camera, whole photos) with KITTI left out instead. Six sets: NYUv2, ETH3D, iBims-1, DDAD and HAMMER whole, plus DIODE published. |
| L298.9 | R | 18 |  | Number of 20 repetitions of the place-redraw bootstrap (each with a different random seed) in which the lower end of the 95% interval of UniK3D-L's unknown-camera whole-photo gain over MoGe-2 (seven sets, point 9.5%) lay… |
| L298.12 | R | 12.6 [3.2, 20.9] |  | Gain (%) of FoundationGeo-1.1 over MoGe-2, unknown camera, whole photos, with ETH3D left out. Six sets equal: NYUv2, KITTI, iBims-1, DDAD and HAMMER whole photos (our runs), plus DIODE published. Places equal within set.… |
| L298.13 | R | 17.1 [7.2, 26.2] |  | As L298.12 for UniK3D-L: gain over MoGe-2, unknown camera, whole photos, six sets without ETH3D (DIODE published). |
| L298.w2 | R | 2 |  | Number of the two models (FoundationGeo-1.1, UniK3D-L) whose unknown-camera whole-photo gain over MoGe-2 has an interval above 0 with ETH3D left out: 2. |
| L299.1 | R | 17.7 [11.0, 23.8] |  | Gain (%) of UniK3D-L over MoGe-2, both true camera, whole photos, with HAMMER left out. Six sets equal: NYUv2, KITTI, ETH3D, iBims-1 and DDAD whole photos (our runs), plus DIODE published. Places equal within set. The in… |
| L299.w1 | R | 0 |  | Number of the four rerun models (MetricAnything, UniK3D-L, FoundationGeo-1.1, UniDepthV2-L) whose gain over MoGe-2 has a 95% place-redraw interval above 0, with both given the true camera, on whole photos, over seven set… |
| L300.2 | R | .199 |  | Mean /e/ of MoGe-2 on KITTI (28 drives as places, photos equal within drive, drives equal), unknown camera, photos cut by the loader, published run. Unit: ln units. |
| L300.3 | R | .143 |  | As L300.2 (MoGe-2 mean /e/ on KITTI, unknown camera, drives equal) on whole photos as stored, using our own run. |
| L300.4 | R | .036 |  | As L300.2 (MoGe-2 mean /e/ on KITTI, cut photos, published run, drives equal) with the true focal length given. |
| L300.5 | R | .088 |  | As L300.3 (MoGe-2 mean /e/ on KITTI, whole photos, our run, drives equal) with the true focal length given. |
| L300.6 | R | .5 [−.3, 1.4] |  | With KITTI left out, the change in points of the gain of MoGe-2+.0407 over MoGe-2 (both true camera): whole-photo gain minus cut-photo gain, as in Table S7's 'Whole minus cut' column. Six sets: NYUv2, ETH3D, iBims-1, DDA… |
| L300.7 | R | −4.1 [−7.1, −.8] |  | With KITTI left out, the change in points of UniDepthV2-L's unknown-camera gain over MoGe-2: whole-photo gain minus cut-photo gain. Six sets: NYUv2, ETH3D, iBims-1, DDAD and HAMMER, with DIODE published in both. The inte… |
| L300.9 | C | 40 |  | Number of KITTI photos on which the MoGe-2 with surface normals was run with one loader step changed at a time (X17): 40. These are the same 40 KITTI photos as in S8's older uncut comparison. |
| L300.w1 | A | 0.5 |  | 'About half': −4.1 / −7.7 = .53. |
| L302.1 | R | 38.8 [20.3, 59.2] |  | Effect of adding .0407 to MoGe-2 with the true camera given (both arms), on KITTI alone (28 drives as places, photos equal within drive), photos cut by the loader, published run. Printed as '38.8% worse', i.e. gain = −38… |
| L302.2 | R | 38.1 [34.0, 42.4] |  | As L302.1 (MoGe-2+.0407 against MoGe-2, both true camera, KITTI alone, drives equal) on whole photos as stored, using our own run. Printed as '38.1% better', i.e. gain = +38.1. |
| L353.w1 | R | 1 |  | Number of single benchmarks whose omission makes the 95% interval of the whole-photo, true-camera harm of the constant include 0 = one (HAMMER; without it 1.9% [-1.7, 5.4], L297.3). |
| L353.w2 | R | 1 | L16.8 | Whole photos (our runs on photos as stored, six benchmarks rerun, DIODE published), unknown camera: of the three rerun leads (MetricAnything, FoundationGeo-1.1, UniK3D-L), the number whose gain over our whole-photo MoGe-… |
| L353.w3 | C | 3 | L16.9 | Number of the five leads (runs of the 18 beating MoGe-2 with an interval above 0) that were rerun on whole photos = three (MetricAnything, FoundationGeo-1.1, UniK3D-L). |
| L353.w4 | R | 1 |  | The whole-photo, unknown-camera result 'only one of the three rerun leads is shown' hangs on one set, ETH3D. Without ETH3D all three are ahead: FoundationGeo-1.1 12.6% [3.2, 20.9] and UniK3D-L 17.1% [7.2, 26.2], while Me… |
| L353.w5 | R | 5 |  | Unknown camera: the number of benchmarks on which c_place has a 95% interval wholly above 0, on both cut photos (Table 4) and whole photos (S8) = five, the same five: NYUv2, KITTI, iBims-1, DDAD, HAMMER. c_place is c aft… |
| L354.8 | R | ≤ .0005 | L621.3 | For each of the five models of section 3.2 (MoGe-2, MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L), we compared our runs on the MoGe loader's cut photos with the published per-photo size errors of [1]. On 179… |
| L354.9 | C | 179 | L621.2 | Number of photos (every 20th of the whole-photo run) used to check our runs against the published errors = 179. |
| L374.w5 | C | 3 | L16.9 | Number of the five leads rerun on whole photos = three (MetricAnything, FoundationGeo-1.1, UniK3D-L). |
| L374.w6 | R | 0 |  | Whole photos (our runs, six benchmarks rerun, DIODE published), true camera: the number of the three rerun leads whose gain over our whole-photo MoGe-2 run with the true camera has a 95% interval above 0 = none (0). Weig… |
| L374.w7 | R | 3 |  | Whole photos, unknown camera, with ETH3D left out: the number of the three rerun leads (MetricAnything, FoundationGeo-1.1, UniK3D-L) whose gain over our whole-photo MoGe-2 run has a 95% interval above 0 = all three. |
| L511.1 | C | 40 | L300.9 | Number of old (exposed) KITTI photos on which MoGe-2, the version that also predicts surface normals, was run again, changing one feeding step at a time. Count of photos. |
| L578.1 | C | 40 | L300.9 | Number of KITTI photos in the X17 feeding-steps run of MoGe-2 (the version that also predicts surface normals): the same 40 KITTI photos as in Table S6. |
| L590.4 | C | 40 | L300.9 | Number of KITTI photos in the X17 run of MoGe-2 (normals version) on loader-cut photos. |
| L590.6 | C | 14 | L296.1 | Number of the 18 published runs of section 5.5 that were not run again by us: 18 minus the 4 re-run models (MetricAnything, FoundationGeo-1.1, UniK3D-L, UniDepthV2-L). |
| L594.3 | C | 40 | L300.9 | Number of KITTI photos in the 191-photo set. These are the same 40 photos as in the X17 run. |
| L609.1 | C | 40 | L300.9 | Number of KITTI photos in the X17 feeding-step run of MoGe-2 (the version that also predicts surface normals): the same 40 KITTI photos as in the S8 comparison 'The same photos in two ways' (40 of the 191 photos of Table… |
| L615.4 | C | 40 | L300.9 | Number of KITTI photos in the X17 run (the same 40 photos used before). |
| L619.1 | C | 3,554 |  | Number of photos in the X22 whole-photo run: all photos of the six benchmarks NYUv2, KITTI, ETH3D, iBims-1, DDAD and HAMMER as stored in the MoGe benchmark, i.e. the seven benchmarks without DIODE. |
| L619.2 | C | 624 |  | Stored width in pixels of NYUv2 photos in the MoGe benchmark (624 by 464). |
| L619.3 | C | 464 |  | Stored height in pixels of NYUv2 photos in the MoGe benchmark (624 by 464). |
| L619.4 | C | 783 |  | Number of the 1,000 DDAD photos of the MoGe benchmark stored with 790 or 973 pixel rows. |
| L619.5 | C | 1,000 |  | Number of DDAD photos in the MoGe benchmark. |
| L619.6 | C | 790 |  | Stored row count (height in pixels) of some DDAD photos in the MoGe benchmark. |
| L619.7 | C | 973 |  | Stored row count (height in pixels) of some DDAD photos in the MoGe benchmark. |
| L619.8 | C | 217 |  | Number of the 1,000 DDAD photos stored with 1,216 rows. |
| L619.9 | C | 1,216 |  | Stored row count (height in pixels) of the remaining 217 DDAD photos in the MoGe benchmark. |
| L619.w1 | C | 6 |  | Number of benchmarks in the X22 whole-photo run ('six benchmarks'): the seven benchmarks without DIODE. |
| L619.w2 | C | 3 |  | Number of fresh agents who read the X22 rules, run program and forecast before the run. |
| L619.w3 | C | 2 |  | Number of faults in the X22 counting program, found by the last reader and repaired after the run began and before any result was read. |
| L619.w4 | C | 1 |  | Number of times the X22 run was made and read ('made and read once'). |
| L621.2 | C | 179 |  | Number of photos in the X22 subsample (every 20th of the 3,554 photos of six benchmarks) on which the loader's cut photo was also run for all five models. |
| L621.3 | R | ≤ .0005 |  | Reproduction tolerance. On the 179-photo subsample, our X22 runs of MoGe-2, MetricAnything, FoundationGeo-1.1, UniK3D-L and UniDepthV2-L on the loader's cut photos match the published per-photo size errors of [1] within … |
| L621.4 | R | .018 |  | Lower end of the range, over the five models and both cameras, of how far our whole-photo (stored, uncut) X22 errors lie from the published (cut) errors on the 179 photos: presumably the median over photos of /e_whole − … |
| L621.5 | R | .040 |  | Upper end of the same range as L621.4: the largest model×camera median over the 179 photos of /e_whole − e_published/ for the five X22 models. Ln units. |
| L621.w1 | R | 5 |  | Number of the five X22 models (MoGe-2, MetricAnything, FoundationGeo-1.1, UniK3D-L, UniDepthV2-L) whose published errors our loader-cut runs reproduce to within .0005 on the median photo of the 179-photo subsample, with … |
| L643.1 | R | 5.4 [2.4, 8.8] |  | Harm of the constant with the true camera on whole photos, DDAD and iBims-1 left out: minus the gain, in %, of MoGe-2 plus .0407 (e+.0407 on every photo) over MoGe-2. Both get the true camera, on whole (stored, uncut) ph… |
| L643.w1 | R | 0 |  | Count, among the four models MetricAnything, UniK3D-L, FoundationGeo-1.1 and UniDepthV2-L, of those whose gain over MoGe-2 with the true camera, on whole photos (X22 run; DIODE published), averaged over the five sets wit… |
| L645.1 | R | 10.8 [2.4, 19.6] |  | Per-set harm of the constant on NYUv2: minus the gain, in %, of MoGe-2 plus .0407 over MoGe-2, both with the true camera, on whole (stored) photos from our X22 run, NYUv2 only. Photos count equally within a place (blocks… |
| L645.2 | R | 20.0 [12.7, 27.8] |  | The same as L645.1 for DDAD: minus the gain, in %, of MoGe-2 plus .0407 over MoGe-2, true camera, whole photos (X22 run). Places are blocks of 80 frame numbers. Printed as positive harm. Interval: 95%, from redrawing pla… |
| L645.3 | R | 20.5 [12.5, 48.4] |  | The same as L645.1 for HAMMER (7 places = scenes): minus the gain, in %, of MoGe-2 plus .0407 over MoGe-2, true camera, whole photos (X22 run). Printed as positive harm. Interval: 95%, from redrawing the 7 places. |
| L645.12 | R | .018 |  | On NYUv2, unknown camera: for each of the five models run (MoGe-2, MetricAnything, FoundationGeo-1.1, UniK3D-L, UniDepthV2-L), the shift of the signed size error e from the loader's cut photo to the stored whole photo (e… |
| L645.13 | R | .033 |  | The same as L645.12. .033 is the largest magnitude over the five models of the shift e_whole - e_cut on NYUv2, unknown camera, in ln units. |
| L645.w1 | R | 5 |  | Count, of the five models run (MoGe-2, MetricAnything, FoundationGeo-1.1, UniK3D-L, UniDepthV2-L), of those that predict the stored whole NYUv2 photo nearer than the loader's cut photo with unknown camera (e_whole - e_cu… |
| L647.1 | R | 13.9 [10.3, 18.2] |  | Harm of the constant without KITTI on cut photos: minus the gain, in %, of MoGe-2 plus .0407 over the published MoGe-2, true camera, cut photos (published errors counted by the X22 program). Averaged over the six sets NY… |
| L647.2 | R | 13.3 [9.7, 17.6] |  | The same as L647.1 on whole photos (X22 run; DIODE published): minus the gain, in %, of MoGe-2 plus .0407 over MoGe-2, true camera, six sets without KITTI. Printed as positive harm. |
| L647.3 | R | .6 [−1.6, 3.0] |  | Without KITTI: the change, in points (whole minus cut), of the gain of FoundationGeo-1.1 over MoGe-2. Unknown camera is presumed. Six sets: NYUv2, ETH3D, iBims-1, DDAD, DIODE (published errors in both ways), HAMMER; plac… |
| L647.4 | R | 9.4 [3.6, 15.2] |  | Minimum over the seven leave-one-benchmark-out averages (six sets each, DIODE published errors when kept) of the gain, in %, of MetricAnything over plain MoGe-2, unknown camera, whole photos (X22 run). Places count equal… |
| L647.5 | R | .112 |  | Size error A of MetricAnything: the mean of /e/ with photos equal within a place, places within a set and sets equal, over the seven benchmarks, unknown camera. It rounds to .112 both on cut photos (published errors) and… |
| L647.11 | R | .051 |  | For each benchmark other than KITTI: the constant (ln units) fitted for MoGe-2 on its errors on the whole photos (X22 run) of the other benchmarks, unknown camera, leaving the target set out. .051 is the smallest of thes… |
| L647.12 | R | .071 |  | The same as L647.11. .071 is the largest of the leave-one-set-out constants fitted on MoGe-2's whole-photo errors (unknown camera) over the non-KITTI target sets, in ln units. |
| L647.13 | R | .041 |  | The leave-one-set-out constant for KITTI: fitted for MoGe-2 on its whole-photo errors (unknown camera) on the other benchmarks, in ln units. It is stated to equal .0407 after rounding ('the same'). |
| L647.14 | R | 17.6 [13.0, 22.7] |  | Harm with the true camera on whole photos of the whole-photo constants: minus the gain, in %, of MoGe-2 plus a per-set constant c_s over MoGe-2, both with the true camera, whole photos (X22 run), seven sets. c_s is the l… |
| L647.15 | R | 1.7 [.3, 3.1] |  | Minus the gain, in %, of MoGe-2 plus a constant of .02 (in place of .0407) over MoGe-2, true camera, whole photos (X22 run; DIODE published), seven sets, places equal within set, sets equal. Printed as positive harm. Int… |
| L647.17 | R | 14.6 [10.4, 19.4] |  | The same as L647.15 with a constant of .06: minus the gain, in %, of MoGe-2 plus .06 over MoGe-2, true camera, whole photos, seven sets. Printed as positive harm. |
| L647.19 | R | .038 |  | On KITTI, unknown camera: the change of UniDepthV2-L's size error e when the stored whole photo is only downscaled to the pixel count of the loader's cut photo (no turn, no cut), compared with the whole photo at its stor… |
| L647.20 | R | .016 |  | The same as L647.19 for UniK3D-L: the change of e between the downscaled and the full-size whole KITTI photo, middle photo, unknown camera, in ln units. |
| L649.1 | R | .76 [.66, .84] |  | c_place (the place part) of the two lines on NYUv2, whole photos (X22 run), unknown camera. MoGe line = mean of MoGe-2 and MetricAnything; Uni line = mean of UniDepthV2-L and UniK3D-L. A line's error a or b at a place is… |
| L649.2 | R | .49 [.34, .71] |  | c_place of the MoGe line vs the Uni line on KITTI (places = drives), whole photos, unknown camera. Defined as in L649.1. Interval: 95%, from redrawing places. |
| L649.3 | R | .65 [.47, .73] |  | c_place of the MoGe line vs the Uni line on iBims-1 (every photo is its own place), whole photos, unknown camera. Defined as in L649.1. Interval: 95%, from redrawing photos. |
| L649.7 | R | .20 [.03, .35] |  | c of the MoGe line vs the Uni line on NYUv2, whole photos (X22 run), unknown camera. Places are blocks of 8 photo numbers. Interval: 95%, from redrawing places. |
| L649.8 | R | −.19 [−.25, −.13] |  | Change of c on NYUv2, whole minus cut, unknown camera, for the MoGe line vs the Uni line. Interval: 95%, paired redraw of places (the same draws for both ways). |
| L649.9 | R | −.28 [−.56, .01] |  | c of the MoGe line vs the Uni line on KITTI (places = drives), cut photos (published errors), true camera. Interval: 95%, from redrawing places. |
| L649.10 | R | .78 [.73, .83] |  | c of the MoGe line vs the Uni line on KITTI, whole photos (X22 run), true camera. Interval: 95%, from redrawing places. |
| L649.11 | R | 1.06 [.78, 1.34] |  | Change of c on KITTI, whole minus cut, true camera, MoGe line vs Uni line. Interval: 95%, paired redraw of places. |
| L649.12 | R | .06 [.02, .10] |  | Change of c on NYUv2, whole minus cut, true camera, MoGe line vs Uni line. Places are blocks of 8 photo numbers. Interval: 95%, paired redraw of places. |
| L649.13 | R | 11.2 [3.9, 17.5] |  | Gain, in %, of the average of the four models of Table 1 (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L) over MetricAnything alone, on whole photos (X22 run). The average's e on a photo is the mean of the fou… |
| L649.14 | R | 11.5 [4.7, 17.5] |  | The same as L649.13 on cut photos (published errors): gain, in %, of the four-model mean-of-signed-errors average over MetricAnything, seven benchmarks, unknown camera presumed. Places equal within set, sets equal. Inter… |
| L649.15 | R | 13.4 [8.2, 18.2] |  | Gain, in %, of the average of all five models run here (MoGe-2, MetricAnything, FoundationGeo-1.1, UniK3D-L, UniDepthV2-L; per photo the mean of the five signed errors e) over MetricAnything, on whole photos (X22 run). S… |
| L649.16 | R | 12.4 [7.4, 16.9] |  | The same as L649.15 on cut photos (published errors): gain, in %, of the five-model mean-of-signed-errors average over MetricAnything. |
| L649.w1 | R | 5 |  | Count of benchmarks where c_place of the MoGe line vs the Uni line, on whole photos with unknown camera, has a 95% interval above 0: NYUv2, KITTI, iBims-1, DDAD and HAMMER, the same five as on cut photos in Table 4. |
| L649.w2 | R | 0 |  | Count, of the six sets run on whole photos (NYUv2, KITTI, ETH3D, iBims-1, DDAD, HAMMER), of those where the change of c_place (whole minus cut, MoGe line vs Uni line, unknown camera) has a 95% interval (paired redraw of … |

### G09_s8_cuts (107 rows)

| id | kind | printed | dup of | description |
|---|---|---|---|---|
| L99.1 | C | 1.7 | L584.9 | Turn, in degrees: the rotation that the MoGe benchmark loader applies, computed from the true intrinsics, to put the optical axis on the ray through the middle of the stored photo. Taken for the middle (median) photo of … |
| L99.2 | C | 4.3 | L584.4 | Turn (degrees) applied by the MoGe loader to the middle (median) photo of iBims-1. |
| L99.3 | C | 6.8 | L584.5 | Turn (degrees) applied by the MoGe loader to the middle (median) photo of DDAD. |
| L99.4 | C | 59 | L585.2 | Share (%) of the field of the stored KITTI photo that is left after the MoGe loader's turn and cut, middle (median) photo of the set. |
| L99.5 | C | 81 | L585.5 | Share (%) of the field of the stored DDAD photo left after the loader's turn and cut, middle photo. |
| L99.6 | C | ≥ 87 | L585.7 | Lower bound of the share (%) of the field left after the loader's turn and cut (middle photo), over the eight sets of Table 4 other than KITTI and DDAD. It equals the HAMMER cell of Table S5. |
| L99.w1 | C | 8 |  | Number of the ten sets of Table 4 whose middle-photo turn is 1.7 degrees or less (Table S5, row 'Turn, degrees'). |
| L99.w2 | C | 5 |  | Number of models for which our own runs show that the published runs of [1] were fed through the MoGe loader: MoGe-2, MetricAnything, FoundationGeo-1.1, UniDepthV2-L and UniK3D-L. The evidence (S8): our runs on the loade… |
| L144.w1 | C | 1 |  | Number of rooms (places) in TUM-Ref: one office. This is why no interval is given for it (S8). |
| L169.1 | C | .6 | L584.8 | Turn (degrees) applied by the MoGe benchmark loader to put the optical axis through the photo middle, for the middle photo of ZEDD. |
| L169.2 | C | 1.7 | L584.9 | Turn (degrees) applied by the MoGe loader for the middle photo of RELLIS-3D. |
| L169.3 | C | .1 | L584.10 | Turn (degrees) applied by the MoGe loader for the middle photo of FIORD. |
| L169.4 | C | ≥ 97 | L585.9 | Minimum over ZEDD, RELLIS-3D and FIORD of the share (%) of the stored photo's field left after the loader's turn and cut (Table S5: 99, 97, 100; middle photo of each set). |
| L300.1 | C | 59 | L585.2 | Share of the field of view of the stored KITTI photo left after the loader's turn and cut (middle photo): 59%. |
| L578.w1 | C | 2 |  | Number of S8 parts whose depth-model runs were made after the 24 December 2026 look at the loader: the X17 run of MoGe-2 on 40 KITTI photos ('What does it') and the X22 run 'Five models on whole photos'. Checkable from r… |
| L578.w2 | C | 0 |  | Number of depth-model runs made for the other S8 comparisons ('for the rest no depth model was run'). They reuse stored older runs and published per-photo errors. |
| L584.1 | C | 1.6 |  | Table S5, NYUv2: the turn in degrees that the MoGe benchmark loader (_process_instance) applies with the true camera, so that the optical axis lies on the ray through the middle of the stored photo. Value for the middle … |
| L584.2 | C | 1.4 |  | Table S5, KITTI: the turn in degrees that the MoGe benchmark loader applies with the true camera to bring the optical axis onto the ray through the middle of the stored photo, middle photo of the set. |
| L584.3 | C | .3 |  | Table S5, ETH3D: the turn in degrees that the MoGe benchmark loader applies with the true camera to bring the optical axis onto the ray through the middle of the stored photo, middle photo of the set. |
| L584.4 | C | 4.3 |  | Table S5, iBims-1: the turn in degrees that the MoGe benchmark loader applies with the true camera to bring the optical axis onto the ray through the middle of the stored photo, middle photo of the set. |
| L584.5 | C | 6.8 |  | Table S5, DDAD: the turn in degrees that the MoGe benchmark loader applies with the true camera to bring the optical axis onto the ray through the middle of the stored photo, middle photo of the set. |
| L584.6 | C | .0 |  | Table S5, DIODE: the turn in degrees that the MoGe benchmark loader applies with the true camera (DIODE focal length as used, 1,321 px per section 3.1) to bring the optical axis onto the ray through the middle of the sto… |
| L584.7 | C | 1.3 |  | Table S5, HAMMER: the turn in degrees that the MoGe benchmark loader applies with the true camera to bring the optical axis onto the ray through the middle of the stored photo, middle photo of the set. |
| L584.8 | C | .6 |  | Table S5, ZEDD: the turn in degrees that the MoGe benchmark loader applies with the true camera to bring the optical axis onto the ray through the middle of the stored photo, middle photo of the set. |
| L584.9 | C | 1.7 |  | Table S5, RELLIS-3D: the turn in degrees that the MoGe benchmark loader applies with the true camera to bring the optical axis onto the ray through the middle of the stored photo, middle photo of the set. |
| L584.10 | C | .1 |  | Table S5, FIORD: the turn in degrees that the MoGe benchmark loader applies with the true camera to bring the optical axis onto the ray through the middle of the stored photo (FIORD photos are our own 70-degree views cut… |
| L585.1 | C | 95 |  | Table S5, NYUv2: the share (%) of the field of the stored photo left after the MoGe benchmark loader's turn (true camera) and cut to the set's shape, middle photo of the set. |
| L585.2 | C | 59 |  | Table S5, KITTI: the share (%) of the field of the stored photo left after the loader's turn (true camera) and cut to the set's shape, middle photo of the set. |
| L585.3 | C | 99 |  | Table S5, ETH3D: the share (%) of the field of the stored photo left after the loader's turn (true camera) and cut to the set's shape, middle photo of the set. |
| L585.4 | C | 90 |  | Table S5, iBims-1: the share (%) of the field of the stored photo left after the loader's turn (true camera) and cut to the set's shape, middle photo of the set. |
| L585.5 | C | 81 |  | Table S5, DDAD: the share (%) of the field of the stored photo left after the loader's turn (true camera) and cut to the set's shape, middle photo of the set. |
| L585.6 | C | 100 |  | Table S5, DIODE: the share (%) of the field of the stored photo left after the loader's turn (true camera) and cut to the set's shape, middle photo of the set. |
| L585.7 | C | 87 |  | Table S5, HAMMER: the share (%) of the field of the stored photo left after the loader's turn (true camera) and cut to the set's shape, middle photo of the set. |
| L585.8 | C | 99 |  | Table S5, ZEDD: the share (%) of the field of the stored photo left after the loader's turn (true camera) and cut to the set's shape, middle photo of the set. |
| L585.9 | C | 97 |  | Table S5, RELLIS-3D: the share (%) of the field of the stored photo left after the loader's turn (true camera) and cut to the set's shape, middle photo of the set. |
| L585.10 | C | 100 |  | Table S5, FIORD: the share (%) of the field of the stored photo (our own 70-degree views cut from fisheye photos) left after the loader's turn (true camera) and cut to the set's shape, middle photo of the set. |
| L587.2 | C | 1,022 |  | Width in pixels of the photos fed in our older runs for ETH3D, DDAD and HAMMER: the lower end of the range (1,022 to 1,024) across these three sets. |
| L587.3 | C | 1,024 |  | Width in pixels of the photos fed in our older runs for ETH3D, DDAD and HAMMER: the upper end of the range (1,022 to 1,024) across these three sets. |
| L590.1 | R | ≤ .001 |  | Agreement between our own run of MoGe-2 (unknown camera, photos cut by the MoGe benchmark loader, benchmark masks, e = median over pixels of ln(d̂/d)) and the per-photo e that [1] published for MoGe-2. Computed per set a… |
| L590.2 | R | ≤ .014 |  | The same agreement measure as L590.1 (median over photos of /e_ours − e_published/ for MoGe-2, unknown camera, loader-cut photos, ln units). This is the bound over ETH3D, DDAD and HAMMER, where our older photos were 1,02… |
| L590.3 | R | .087 |  | KITTI, the 40 photos of Table S6, unknown camera: median over photos of /e of our older run of MoGe-2 (normals version) on the uncut stored photos (input shorter side 384 px, model's own mask, e = ln(median d̂ / median d… |
| L590.5 | R | ≤ .0003 |  | X17 run of MoGe-2 (normals version) on the 40 loader-cut KITTI photos with the true camera: median over photos of /e_X17 − e published by [1] for that MoGe-2 version with true camera/, in ln units. |
| L590.8 | R | ≤ .001 |  | TUM-Ref, 215 loader-cut photos: median over photos of /e of our run − e published by [1]/, in ln units, for each of the five models of section 3.2 (MoGe-2, MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L), with… |
| L590.w1 | R | 4 |  | Number of models besides MoGe-2 (MetricAnything, FoundationGeo-1.1, UniK3D-L, UniDepthV2-L) for which our later X22 runs on the loader's cut photos (every 20th photo of six benchmarks, 179 photos) reproduce the per-photo… |
| L590.w2 | C | 1 |  | Number of places (offices or rooms) behind the 215 TUM-Ref photos. |
| L590.w3 | R | 5 |  | Number of the five models of section 3.2 (MoGe-2, MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L) for which our runs on the 215 loader-cut TUM-Ref photos reproduce the per-photo e published with [1] to within … |
| L592.1 | R | .009 |  | TUM-Ref, 215 photos, unknown camera, our runs: for each of the four averaged models (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L), the median over photos of /e on uncut stored photos − e on loader-cut photo… |
| L592.2 | R | .016 |  | Same measure as L592.1 (TUM-Ref, unknown camera, median over 215 photos of /e_uncut − e_cut/ per averaged model, ln units). The printed value is the largest of the four per-model medians. |
| L592.3 | R | .070 |  | TUM-Ref, unknown camera: median over the 215 photos of /e_uncut − e_cut/ for MoGe-2 (our runs; mask changed in the uncut run), in ln units. |
| L592.w1 | C | 1 | L590.w2 | Number of rooms (places) in TUM-Ref, which is why no interval is given. |
| L594.1 | C | 191 |  | Number of photos for which we have both our older runs on uncut stored photos and the published runs of [1] on loader-cut photos, across four benchmarks (NYUv2 40, KITTI 40, ETH3D 31, DIODE 80). |
| L594.2 | C | 40 |  | Number of NYUv2 photos in the 191-photo set that has both our older uncut runs and published runs. |
| L594.4 | C | 31 |  | Number of ETH3D photos in the 191-photo set that has both our older uncut runs and published runs. |
| L594.5 | C | 80 |  | Number of DIODE photos in the 191-photo set that has both our older uncut runs and published runs. |
| L594.7 | C | 80 | L594.5 | Number of DIODE photos among the 191 (photos on which the loader changes nothing). |
| L594.8 | C | 191 | L594.1 | Total photos in the comparison set. |
| L594.9 | R | .04 |  | On the 80 DIODE photos of Table S6 (the loader changes nothing there), unknown camera: median over photos of /e of our older run of MoGe-2 (normals version; input shorter side 384 px, model's own mask, e = ln(median d̂ /… |
| L594.10 | R | .09 |  | Same as L594.9 for UniDepthV2-L: on the 80 DIODE photos, unknown camera, median over photos of /e of our older run (shorter side 384 px, own mask, ratio-of-medians score) − e published by [1] (benchmark mask, median-of-l… |
| L594.w1 | C | 4 |  | Number of benchmarks in the 191-photo comparison set: NYUv2, KITTI, ETH3D and DIODE. |
| L594.w2 | C | 0.5 |  | Ratio of the image tokens that MoGe-2 receives in our older runs (input shorter side 384 px) to those it receives in the published or benchmark-setting runs. |
| L596.1 | C | 191 | L594.1 | Number of photos behind Table S6. |
| L600.2 | R | 9.3 [4.5, 13.7] |  | Table S6, unknown camera, cut (published): gain in size error of MoGe-2 plus the constant .0407 (published per-photo e of [1] for the MoGe-2 version with surface normals, plus .0407 on every photo) over the same publishe… |
| L600.3 | R | 12.7 [6.6, 18.5] |  | Table S6, unknown camera, uncut (ours): gain in size error of MoGe-2 plus .0407 (our older run of the MoGe-2 version with surface normals on the uncut stored photos, input shorter side 384 px, model's own mask, e = ln(me… |
| L600.4 | R | −18.8 [−30.3, −8.6] |  | Table S6, true camera, cut (published): gain of MoGe-2 plus .0407 over MoGe-2, both the published per-photo e of [1] for the MoGe-2 version with surface normals, given the true focal length (DIODE 1,321 px). Loader-cut p… |
| L600.5 | R | 2.5 [−5.4, 10.0] |  | Table S6, true camera, uncut (ours): gain of MoGe-2 plus .0407 over MoGe-2, both our older runs of the normals version on uncut stored photos (shorter side 384 px, own mask, ratio-of-medians score), given the true focal … |
| L601.1 | R | 17.2 [7.1, 26.0] |  | Table S6, unknown camera, cut (published): gain in size error of the published MetricAnything run of [1] over the published run of the MoGe-2 version with surface normals. Loader-cut photos, benchmark masks, e = median o… |
| L601.2 | R | 3.8 [−8.1, 14.2] |  | Table S6, unknown camera, uncut (ours): gain in size error of our older MetricAnything run over our older run of the MoGe-2 version with normals. Both on uncut stored photos, input shorter side 384 px, each model's own m… |
| L601.3 | R | −27.9 [−44.4, −13.9] |  | Table S6, true camera, cut (published): gain of the published MetricAnything run of [1] over the published MoGe-2 (normals version), both given the true focal length (DIODE 1,321 px). Loader-cut photos, benchmark masks, … |
| L601.4 | R | −28.8 [−43.6, −16.1] |  | Table S6, true camera, uncut (ours): gain of our older MetricAnything run over our older MoGe-2 (normals version), both given the true focal length (DIODE 1,321 px). Uncut photos, shorter side 384 px, own masks, ratio-of… |
| L602.1 | R | 18.4 [2.2, 31.9] |  | Table S6, unknown camera, cut (published): gain of the published FoundationGeo-1.1 run of [1] over the published MoGe-2 (normals version). Loader-cut photos, benchmark masks, median-of-ln score. Set: the 191 photos (NYUv… |
| L602.2 | R | −6.6 [−25.8, 9.7] |  | Table S6, unknown camera, uncut (ours): gain of our older FoundationGeo-1.1 run over our older MoGe-2 (normals version). Uncut stored photos, shorter side 384 px, own masks, e = ln(median d̂ / median d). Set: the 191 pho… |
| L602.3 | R | −30.0 [−51.2, −12.2] |  | Table S6, true camera, cut (published): gain of the published FoundationGeo-1.1 run of [1] over the published MoGe-2 (normals version), both given the true focal length (DIODE 1,321 px). Loader-cut photos, benchmark mask… |
| L602.4 | R | −3.4 [−17.6, 9.1] |  | Table S6, true camera, uncut (ours): gain of our older FoundationGeo-1.1 run over our older MoGe-2 (normals version), both given the true focal length (DIODE 1,321 px). Uncut photos, shorter side 384 px, own masks, ratio… |
| L603.1 | R | −4.0 [−25.2, 12.8] |  | Table S6, unknown camera, cut (published): gain of the published UniDepthV2-L run of [1] over the published MoGe-2 (normals version). Loader-cut photos, benchmark masks, median-of-ln score. Set: the 191 photos (NYUv2 40,… |
| L603.2 | R | −58.3 [−81.1, −38.8] |  | Table S6, unknown camera, uncut (ours): gain of our older UniDepthV2-L run over our older MoGe-2 (normals version). Uncut stored photos, shorter side 384 px, own masks, e = ln(median d̂ / median d). Set: the 191 photos. … |
| L603.3 | R | −35.5 [−74.9, −6.6] |  | Table S6, true camera, cut (published): gain of the published UniDepthV2-L run of [1] over the published MoGe-2 (normals version), both given the true camera (DIODE focal length 1,321 px). Loader-cut photos, benchmark ma… |
| L603.4 | R | −18.1 [−46.7, 3.6] |  | Table S6, true camera, uncut (ours): gain of our older UniDepthV2-L run over our older MoGe-2 (normals version), both given the true camera (DIODE 1,321 px). Uncut photos, shorter side 384 px, own masks, ratio-of-medians… |
| L604.1 | R | −.182 |  | Table S6 last row, unknown camera, cut (published): mean signed size error e (ln units, negative = too near) of the published run of [1] for the MoGe-2 version with surface normals, on the 40 KITTI photos of Table S6. Lo… |
| L604.2 | R | −.097 |  | Table S6 last row, unknown camera, uncut (ours): mean signed e (ln units) of our older run of MoGe-2 (normals version) on the 40 uncut stored KITTI photos. Input shorter side 384 px, model's own mask, e = ln(median d̂ / … |
| L604.3 | R | −.001 |  | Table S6 last row, true camera, cut (published): mean signed e (ln units) of the published MoGe-2 (normals version) run of [1], given the true focal length, on the 40 loader-cut KITTI photos. Benchmark masks, median-of-l… |
| L604.4 | R | −.080 |  | Table S6 last row, true camera, uncut (ours): mean signed e (ln units) of our older run of MoGe-2 (normals version), given the true focal length, on the 40 uncut stored KITTI photos. Shorter side 384 px, own mask, ratio-… |
| L607.1 | R | 21.3 [15.0, 29.1] |  | With the true camera on the 191 photos of Table S6: the uncut (our older runs) gain minus the cut (published runs of [1]) gain of MoGe-2 plus .0407 over MoGe-2 (normals version), in percentage points. Gains are 100·(1 − … |
| L607.2 | R | 50.1 [20.4, 88.2] |  | KITTI only (the 40 photos of Table S6), true camera, cut (published runs of [1] for the MoGe-2 version with normals; loader-cut photos, benchmark masks, median-of-ln score): gain of MoGe-2 plus .0407 over MoGe-2 = 100·(1… |
| L607.3 | R | 36.5 [27.9, 44.7] |  | KITTI only (the 40 photos of Table S6), true camera, uncut (our older runs of the MoGe-2 version with normals; shorter side 384 px, own mask, ratio-of-medians score): gain of MoGe-2 plus .0407 over MoGe-2 = 100·(1 − mean… |
| L607.4 | R | −14.1 [−26.1, −3.4] |  | Table S6 set without KITTI (NYUv2 40, ETH3D 31, DIODE 80 = 151 photos, three sets equal), true camera, cut (published runs of [1], MoGe-2 normals version, loader-cut photos, benchmark masks, median-of-ln score): gain of … |
| L607.5 | R | −9.1 [−20.4, .9] |  | Table S6 set without KITTI (NYUv2 40, ETH3D 31, DIODE 80, three sets equal), true camera, uncut (our older runs of MoGe-2 normals version; shorter side 384 px, own mask, ratio-of-medians score): gain of MoGe-2 plus .0407… |
| L607.6 | R | −30.5 [−69.9, −.3] |  | NYUv2 only (the 40 photos of Table S6), true camera, uncut (our older runs of MoGe-2 normals version; shorter side 384 px, own mask, ratio-of-medians score): gain of MoGe-2 plus .0407 over MoGe-2 = 100·(1 − mean/e/_new /… |
| L607.7 | R | −4.2 [−26.5, 14.0] |  | ETH3D only (the 31 photos of Table S6), true camera, uncut (our older runs of MoGe-2 normals version; shorter side 384 px, own mask, ratio-of-medians score): gain of MoGe-2 plus .0407 over MoGe-2 = 100·(1 − mean/e/_new /… |
| L607.8 | R | −6.6 [−19.4, 3.3] |  | DIODE only (the 80 photos of Table S6), true camera (focal length 1,321 px), uncut (our older runs of MoGe-2 normals version; shorter side 384 px, own mask, ratio-of-medians score; the loader changes nothing on DIODE): g… |
| L607.9 | R | 8.7 [−2.6, 19.0] |  | Unknown camera, cut (published runs of [1], loader-cut photos, benchmark masks, median-of-ln score), the 191 photos of Table S6: gain of MetricAnything over MoGe-2 plus .0407 (the MoGe-2 version with normals, e + .0407 p… |
| L607.10 | R | −10.2 [−25.6, 2.4] |  | Unknown camera, uncut (our older runs, shorter side 384 px, own masks, ratio-of-medians score), the 191 photos: gain of MetricAnything over MoGe-2 plus .0407 (MoGe-2 normals version) = 100·(1 − mean/e/_MetricAnything / m… |
| L607.11 | R | 10.0 [−6.3, 23.9] |  | Unknown camera, cut (published runs of [1]), the 191 photos: gain of FoundationGeo-1.1 over MoGe-2 plus .0407 (MoGe-2 normals version) = 100·(1 − mean/e/_FoundationGeo / mean/e/_MoGe-2+.0407), positive = less error. Phot… |
| L607.12 | R | −22.2 [−44.2, −4.2] |  | Unknown camera, uncut (our older runs), the 191 photos: gain of FoundationGeo-1.1 over MoGe-2 plus .0407 (MoGe-2 normals version) = 100·(1 − mean/e/_FoundationGeo / mean/e/_MoGe-2+.0407), positive = less error. Photos eq… |
| L607.13 | R | −14.7 [−37.9, 4.0] |  | Unknown camera, cut (published runs of [1]), the 191 photos: gain of UniDepthV2-L over MoGe-2 plus .0407 (MoGe-2 normals version) = 100·(1 − mean/e/_UniDepthV2-L / mean/e/_MoGe-2+.0407), positive = less error. Photos equ… |
| L607.14 | R | −81.4 [−109.0, −59.6] |  | Unknown camera, uncut (our older runs), the 191 photos: gain of UniDepthV2-L over MoGe-2 plus .0407 (MoGe-2 normals version) = 100·(1 − mean/e/_UniDepthV2-L / mean/e/_MoGe-2+.0407), positive = less error. Photos equal wi… |
| L607.w1 | R | 2 |  | Number of the two ways (cut published, uncut ours) in which the point gain of MoGe-2 plus .0407 over MoGe-2 (normals version), true camera, on the Table S6 photos without KITTI is negative (L607.4 −14.1, L607.5 −9.1). |
| L607.w2 | R | 0 |  | Number of (model, way) cases, for MetricAnything, FoundationGeo-1.1 and UniDepthV2-L in each way (cut published, uncut ours), in which the true-camera gain over MoGe-2 (normals version) on the 191 photos of Table S6 has … |
| L607.w3 | R | 0 |  | Number of (model, way) cases, for MetricAnything, FoundationGeo-1.1 and UniDepthV2-L in each way, in which the unknown-camera gain over MoGe-2 plus .0407 (normals version) on the 191 photos has a 95% interval entirely ab… |
| L607.w4 | R | 2 |  | Number of the two ways (cut published, uncut ours) in which the unknown-camera gain of MoGe-2 plus .0407 over MoGe-2 (normals version) on the 191 photos is positive. Both also have intervals above 0: L600.2 9.3 [4.5, 13.… |
| L617.1 | R | .83 [.58, .92] |  | On NYUv2, using the 40 NYUv2 photos of the 191-photo S8 comparison: the correlation across places (blocks of 8 photo numbers) between two errors. One is the MoGe line error, the mean of the per-place errors of MoGe-2 wit… |
| L617.2 | R | .77 [.55, .88] |  | Same as L617.1 (correlation across NYUv2 places between the MoGe line and UniDepthV2-L errors, 40 NYUv2 photos), on uncut photos: our older runs with shorter side 384 px, each model's own mask and the score ln(median d̂ … |
| L617.3 | R | 17.5 [3.6, 28.4] |  | Gain of the average of MetricAnything, FoundationGeo-1.1 and UniDepthV2-L (equal weights on log depth, as in section 5.1) over MetricAnything. Data: the 191 photos of S8 (NYUv2 40, KITTI 40, ETH3D 31, DIODE 80), cut phot… |
| L617.4 | R | 10.0 [−1.1, 19.7] |  | Same as L617.3 (gain of the three-model average over MetricAnything on the 191 photos, places and sets equal, unknown camera), on uncut photos from our older runs (shorter side 384 px, own masks, score ln of the ratio of… |
| L617.5 | R | 28.0 [17.0, 36.9] |  | Same as L617.3 (gain of the three-model average over MetricAnything on the 191 photos, cut, published runs, places and sets equal) with the true camera. Unit %. Interval from redrawing places. |
| L617.6 | R | 30.8 [23.8, 36.9] |  | Same as L617.4 (gain of the three-model average over MetricAnything on the 191 photos, uncut, our older runs, places and sets equal) with the true camera. Unit %. Interval from redrawing places. |
| L617.w1 | R | 0 |  | On each of KITTI, ETH3D and DIODE (S8 subsets of the 191 photos): the number of the two ways (cut/published, uncut/our older runs) in which the place-to-place correlation of L617.1 between the MoGe line and UniDepthV2-L … |
| L645.11 | C | 95 | L585.1 | Share (%) of the field of the stored NYUv2 photo that is left after the MoGe loader's turn and cut, for the middle photo of the set. |

### G10_x17 (43 rows)

| id | kind | printed | dup of | description |
|---|---|---|---|---|
| L609.2 | R | ≤ .0001 |  | Reproduction tolerance of the X17 run against our older runs. For MoGe-2 with normals on the 40 KITTI photos, take the X17 configurations that mimic our older uncut runs: whole photos, shorter side 384 px (about half the… |
| L609.3 | R | ≤ .0005 |  | Reproduction tolerance of the X17 run against the published run. For MoGe-2 with normals on the same 40 KITTI photos, take the X17 configurations that mimic the published feeding: photo turned and cut by the MoGe benchma… |
| L609.w1 | C | 2 |  | Number of fresh agents who read the X17 rules and programs before the run. |
| L611.1 | R | −.071 [−.082, −.060] |  | Effect of the 2:1 cut at equal token count on MoGe-2 with normals, unknown camera, X17 run, 40 KITTI photos. Run four configurations: turn off or on × 1,800 or 3,600 image tokens. In each, compute the mean signed error ē… |
| L611.2 | R | +.083 [.074, .093] |  | Same as L611.1 but with the true camera: the true focal length is given to MoGe-2 with normals. Mean over the four comparisons (turn off/on × 1,800/3,600 tokens) of ē(cut 2:1) − ē(whole), where ē uses all measured points… |
| L611.5 | R | .87 [.75, 1.03] |  | Share of the whole difference explained by the cut, unknown camera: the ratio of the cut effect (L611.1, −.071) to the whole difference (L611.6, −.082). MoGe-2 with normals, 40 KITTI photos, X17 run. Unitless. Interval: … |
| L611.6 | R | −.082 |  | The 'whole difference' to be explained, unknown camera. Use the same measure as L611.1: mean signed error over all measured points, drives counted equally. It is ē of MoGe-2 with normals on the 40 KITTI photos in the X17… |
| L611.7 | R | 1.00 [.90, 1.11] |  | Share of the whole difference explained by the cut, true camera: the ratio of the cut effect (L611.2, +.083) to the whole difference (L611.8, +.083). MoGe-2 with normals, 40 KITTI photos, X17. Unitless. Interval from red… |
| L611.8 | R | +.083 |  | The whole difference with the true camera. Use the same measure as L611.1: mean signed error over all measured points, drives counted equally. It is ē of MoGe-2 with normals on the 40 KITTI photos in the X17 configuratio… |
| L611.11 | R | −.028 |  | Effect of 3,600 instead of 1,800 image tokens on the mean signed error of MoGe-2 with normals, unknown camera, X17, 40 KITTI photos. Same measure as L611.1: all measured points, drives counted equally. Presumably the mea… |
| L611.12 | R | −.012 |  | Same as L611.11 (3,600 minus 1,800 tokens, mean signed error of MoGe-2 with normals, 40 KITTI photos, drives equal), with the true camera. Ln units; no interval. |
| L611.13 | R | +.016 |  | Effect of the loader's turn, which rotates the view so the optical axis runs through the middle. Computed as ē(with turn) − ē(without turn) for MoGe-2 with normals, unknown camera, X17, 40 KITTI photos, all measured poin… |
| L611.14 | R | −.002 |  | Same as L611.13 (turn effect on the mean signed error of MoGe-2 with normals, 40 KITTI photos, drives equal), with the true camera. Ln units; no interval. |
| L611.15 | R | 40 |  | Count of the 40 KITTI photos whose signed error e for MoGe-2 with normals moves in the direction of the mean cut effect: down without the camera and up with it, as for L611.1 and L611.2. The paper claims all 40 of 40. Co… |
| L611.16 | R | −.079 [−.092, −.068] |  | Split of the cut effect, unknown camera, mean over the two comparisons without the turn (1,800 and 3,600 tokens). This part is the change in the prediction on the same measured points. Per photo, compute e_cut(P∩) − e_wh… |
| L611.17 | R | +.081 [.071, .092] |  | Same as L611.16 (cut effect on the same measured points, mean over the two no-turn comparisons, MoGe-2 with normals, 40 KITTI photos, drives equal), with the true camera. Ln units. Interval from redrawing drives. |
| L611.18 | R | +.003 |  | The rest of the no-turn cut effect, due to the change of scored points, unknown camera. Per photo, compute e_whole(P∩) − e_whole(all measured points of the whole photo), so that this term plus L611.16 gives the total no-… |
| L611.19 | R | +.002 |  | Same as L611.18 (change of scored points, no-turn comparisons, MoGe-2 with normals, 40 KITTI photos, drives equal), with the true camera. Ln units, no interval. |
| L611.20 | A | 1.66 |  | Ratio of image tokens per pixel of the cut photo to the whole KITTI photo at the same token count. At equal height, this equals the pixel area of the whole stored photo divided by that of the 2:1 cut: 1242/750 = 1.656, w… |
| L611.21 | R | −.053 [−.066, −.040] |  | Cut effect at equal tokens per pixel, unknown camera: ē(2:1 cut photo) − ē(whole photo) for MoGe-2 with normals on the 40 KITTI photos, with the whole photo given about 1.66× the tokens of the cut so that tokens per pixe… |
| L611.22 | R | +.091 [.081, .102] |  | Same as L611.21 (cut effect at equal tokens per pixel, MoGe-2 with normals, 40 KITTI photos, drives equal), with the true camera. Ln units. Interval from redrawing drives. |
| L613.2 | R | 38.4 [30.7, 45.1] |  | Gain of MoGe-2 plus the constant .0407 (added to ln predicted depth, section 5.4) over MoGe-2 with normals, X17 run. Settings: true camera, 3,600 tokens, no turn, section 3.1 score (e = median over measured points of ln(… |
| L613.3 | R | .089 |  | Mean size error mean/e/ of MoGe-2 with normals, X17. Settings: true camera, 3,600 tokens, no turn, section 3.1 score, whole stored KITTI photos, 40 photos, photos equal within drive and drives equal. Ln units. |
| L613.4 | R | .055 |  | Mean size error mean/e/ of MoGe-2 with normals plus the constant .0407. Settings: true camera, 3,600 tokens, no turn, section 3.1 score, whole KITTI photos, 40 photos, drives equal. Ln units. |
| L613.5 | R | −50.2 [−88.1, −20.6] |  | Gain of MoGe-2 plus the constant .0407 over MoGe-2 with normals, X17. Settings: true camera, 3,600 tokens, no turn, section 3.1 score, KITTI photos cut to 2:1 (no turn), 40 photos, drives equal. Unit %; negative = the co… |
| L613.6 | R | .036 |  | Mean size error mean/e/ of MoGe-2 with normals, X17. Settings: true camera, 3,600 tokens, no turn, section 3.1 score, KITTI photos cut to 2:1, 40 photos, drives equal. Ln units. |
| L613.7 | R | .055 |  | Mean size error mean/e/ of MoGe-2 with normals plus the constant .0407. Settings: true camera, 3,600 tokens, no turn, cut 2:1 KITTI photos, 40 photos, drives equal. Ln units. |
| L613.8 | R | 66.5 |  | Field of view in degrees implied by MoGe-2's (with normals) own focal-length estimate without the camera on the cut KITTI photos: FOV = 2·atan(W / (2·f̂)) per photo, median ('middle photo') over the 40 cut photos. X17 ru… |
| L613.9 | C | 54.9 |  | True field of view in degrees of the cut (2:1) KITTI photos, median over the 40 photos, computed from the KITTI camera files: 2·atan(W/(2f)). |
| L613.10 | R | 84.4 |  | Field of view in degrees implied by MoGe-2's (with normals) focal-length estimate without the camera on the whole stored KITTI photos, median over the 40 photos. X17 run. |
| L613.11 | C | 81.4 |  | True field of view in degrees of the whole stored KITTI photos, median over the 40 photos, from the camera files. |
| L613.12 | R | +2.09 |  | Mean over the 40 cut KITTI photos of the per-photo depth shift Δ = d̂_true camera(p) − d̂_unknown camera(p), in metres, for MoGe-2 with normals (X17). The paper states that Δ is the same for every point p of a photo; pos… |
| L613.13 | R | +.37 |  | Same as L613.12 (mean per-photo depth shift in metres from giving the true camera to MoGe-2 with normals) on the whole stored KITTI photos, 40 photos. |
| L613.14 | R | +.179 [.162, .195] |  | With the true camera, the change caused by the cut (cut 2:1 minus whole) in MoGe-2's (with normals) signed ln error ln(d̂/d) for points whose true depth is under 8 m. 40 KITTI photos, drives equal, ln units, positive = f… |
| L613.16 | R | −.009 [−.022, .004] |  | Same as L613.14 (change caused by the cut in MoGe-2's signed ln error, true camera, 40 KITTI photos, drives equal) for points whose true depth is beyond 30 m. Ln units. Interval from redrawing drives. |
| L613.19 | R | +.106 |  | Signed ln error ln(d̂/d) of MoGe-2 with normals on the cut KITTI photos with the true camera, for points with true depth under 8 m. Positive = too far. Aggregated over the 40 photos. |
| L613.21 | R | −.118 |  | Signed ln error of MoGe-2 with normals on the cut KITTI photos with the true camera, for points with true depth beyond 30 m. Negative = too near. Aggregated over the 40 photos. |
| L613.22 | R | 12 |  | Depth threshold in metres below which adding the constant .0407 raises the /ln error/ of MoGe-2 (with normals) on the cut KITTI photos with the true camera: points nearer than 12 m are harmed. 40 photos. |
| L613.23 | R | 18 |  | Depth in metres beyond which the constant .0407 lowers MoGe-2's (with normals) error for the points on most (more than half) of the 40 cut KITTI photos, true camera. |
| L613.w1 | C | 0.5 |  | Share of all measured points of the 40 cut KITTI photos whose true depth is under 12 m. Printed as 'about half of all'. |
| L615.2 | R | −.132 [−.152, −.110] |  | Signed size error of MoGe-2 with normals on the flatter strip (full width of the 2:1 cut, middle 60% of its height) minus that on the whole stored photo, on the same measured points, unknown camera. 40 KITTI photos, phot… |
| L615.3 | R | +.008 [−.005, .023] |  | Same as L615.2 (strip minus whole photo, signed error on the same points, MoGe-2 with normals, 40 KITTI photos, drives equal), with the true camera. Ln units. Interval from redrawing drives. |
| L615.5 | C | 31 |  | Number of the 40 X17 KITTI photos recorded on a single day: the most frequent recording date among the drives of these photos. |

### G11_cameras (35 rows)

| id | kind | printed | dup of | description |
|---|---|---|---|---|
| L75.4 | C | 1 |  | Relative misfit between the focal length used for DIODE (1,321 px on both axes) and the focal length that fits the DIODE photos. S6 estimates the fit from pure-rotation pairs of photos 20 degrees apart within each scan: … |
| L351.2 | C | ~1,336 | L534.10 | Focal length in pixels in the width direction that fits the DIODE photos as held by the MoGe benchmark = about 1,336. It comes from the rotation-only pair check of S6 (607 usable pairs of views 20 degrees apart, from all… |
| L351.3 | C | 1,321 | L534.11 | Focal length in pixels in the height direction that fits the DIODE photos (same pair check as L351.2) = about 1,321. |
| L351.5 | A | 1 | L75.4 | Relative shortfall of the used width focal length (1,321) against the fitted width focal length (1,336): (1,336 - 1,321)/1,321 = about 1.1%, printed as 'the missing 1%'. |
| L512.2 | C | 1 | L75.4 | Relative shortfall (%) of the DIODE focal length used in width (1,321 px) against the width focal length measured from the photos (about 1,336 px; pairs of views of one scan, S6). Printed as 'the missing 1% in width'. |
| L532.w1 | C | 1 |  | The number of public checks of DIODE's camera file that the authors know of, stated as 'the one public check that we know' = 1 (issue 20 of the DIODE devkit, [40]). |
| L534.1 | C | 675 |  | Count of all photo pairs within a single DIODE scan (photos as held in the MoGe benchmark) whose views are nominally 20 degrees apart. Every such pair was formed, giving 675 pairs. |
| L534.3 | C | 607 |  | Count of the 675 pairs that passed the usability mark fixed before the check. |
| L534.4 | C | 20 |  | Count of distinct DIODE scans that contribute at least one of the 607 usable pairs = 20, that is, every scan. |
| L534.5 | C | 6 |  | Count of distinct DIODE scenes among the scans that contribute usable pairs = 6, that is, every scene. |
| L534.6 | C | 68, |  | Count of pairs that failed the mark fixed before the check = 68 (the remainder of the 675 after the 607 usable pairs). |
| L534.10 | C | ~1,336 |  | Focal length in the width direction (fx, in pixels, for DIODE photos of 1,024×768 as held in the MoGe benchmark), estimated from rotation-only pairs of views from one spot (shift between matched points, no depth), aggreg… |
| L534.11 | C | 1,321 |  | Focal length in the height direction (fy, in pixels), estimated from the same rotation-only pairs and aggregated over the 607 usable pairs. Printed as 'about 1,321'. |
| L534.12 | C | 20.0 |  | Turn angle between the two views of a pair, fitted together with the focal length without using the nominal angle in the file names, aggregated over the usable pairs = 20.0 degrees. |
| L534.w1 | C | 68 |  | Count of the 68 failed pairs that come from indoor DIODE scans = 68 ('all indoors'). |
| L534.w2 | C | >34 |  | Count of the 68 failed pairs that failed because they had too few matching points: 'most of them', that is, more than 34 of 68. |
| L534.w3 | C | 607 |  | Count of usable pairs whose best-fitting focal length lies within ±5% of 1,321 px, that is, in [1,255, 1,387] = 607 of 607 ('in every usable pair'). The focal length of each pair comes from the shift between two views of… |
| L534.w4 | C | 0 |  | Count of usable pairs whose best-fitting focal length lies within ±5% of the camera-file value (886.81 px in width, 927.06 px in height) = 0 ('in none'). |
| L538.1 | C | ~1.4 |  | Result of a simulation with made-up rooms. Suppose depth files hold ray lengths but a wall-squaring fit like that of [40] reads them as depth along the camera axis. The quantity is the ratio of the focal length such a fi… |
| L538.2 | C | 1.3 |  | Lower end of the range that holds the middle half of all wall pairs (read as the 25th percentile) of the same simulated ratio between fitted and true focal length. |
| L538.3 | C | 1.6 |  | Upper end of the range that holds the middle half of all wall pairs (read as the 75th percentile) of the same simulated ratio between fitted and true focal length. |
| L651.1 | C | 23 |  | Number of published runs of [1] with the true camera that we have: MoGe-2, the 18 runs of section 5.5, and 4 runs available only with the true camera. The claim is that all of them have a positive mean signed error on HA… |
| L651.3 | R | +.104 |  | Smallest, over the 23 published runs with the true camera, of the mean signed size error e on HAMMER (cut photos, published per-photo errors). Positive = predicted too far. ln units. |
| L651.4 | R | +.242 |  | Median ('middle run', the 12th of 23 when sorted) over the same 23 published runs of the mean signed error e on HAMMER with the true camera (cut photos). ln units. |
| L651.5 | C | 582 |  | Number of image pairs processed in the HAMMER camera check when one program error was found and repaired. The run was then repeated in full. |
| L651.6 | C | 158 |  | Number of usable image pairs on ETH3D, the control set of the focal-length check (two photos of one recording plus the measured depth of the first, with enough points and enough turn). The claim is that all 158 give a fo… |
| L651.7 | C | 9 |  | Number of ETH3D scenes that the 158 usable pairs come from. |
| L651.9 | C | 342 |  | Number of usable image pairs on HAMMER in the focal-length check. |
| L651.10 | C | 1,463 |  | Total number of image pairs tried on HAMMER in the focal-length check. The others had too few points or turned too little. |
| L651.11 | C | 7 |  | Number of HAMMER scenes that the 342 usable pairs come from (all of them). |
| L651.12 | R | 89 |  | Share (%) of the 342 usable HAMMER pairs whose estimated focal length lies within 5% of the focal length in HAMMER's camera file. |
| L651.14 | R | ≤ 2 |  | For every one of the 7 HAMMER scenes, the median ('middle') usable pair's focal-length estimate lies within 2% of the file value. That is, the largest deviation over the scenes of the per-scene median estimate from the f… |
| L651.16 | R | ≤ 2 | L651.14 | Restates L651.14: the file's focal length is right within about 2% by the per-scene median pairs on HAMMER. |
| L651.w1 | C | 4 |  | Number of published runs of [1] that we have only with the true camera, counted in the 23 runs of the HAMMER statement. |
| L651.w2 | C | 1 |  | Number of program errors found and repaired during the HAMMER focal-length check (after 582 pairs; the run was then repeated in full). |

### G12_s7_truth (161 rows)

| id | kind | printed | dup of | description |
|---|---|---|---|---|
| L253.2 | C | 3 | L559.4 | Number of RELLIS-3D photos without a planted fault that both readers called wrong (depth beside the things) in the S7 check. |
| L253.3 | C | 13 | L559.1 | Number of RELLIS-3D photos without a planted fault that were drawn and judged in the S7 check, one per place. |
| L253.5 | C | 55 | L554.9 | Smallest misfit that matters among NYUv2, iBims-1 and DIODE: the up/down misfit in pixels, different from place to place, that would alone give the Table 4 truth scatter. The value is NYUv2's (55 px on 640 px wide photos… |
| L352.w1 | C | 7 |  | Number of the ten sets of Table 4 on which the after-the-fact check whether the measured depth lies on the things in the photos (S7, two agent readers, planted faults) gave the outcome 'cannot be judged' = seven: KITTI, … |
| L356.5 | C | 3 | L559.4 | Number of RELLIS-3D photos (without a planted fault, in the S7 check) in which both readers saw the measured depth lie beside the things = 3. |
| L356.6 | C | 13 | L559.1 | Number of RELLIS-3D photos without a planted fault in the S7 check = 13. |
| L368.w3 | C | 7 | L352.w1 | Number of the ten sets on which the after-the-fact check of the measured depth could not decide = seven. |
| L538.w1 | C | 5 | L568.1 | Count of DIODE photos checked in S7 on which the readers saw the measured depth lie on the things in the photo = 5 (of 5). |
| L544.1 | C | 80 |  | S7 check: number of photos without a planted fault onto which the measured depth was drawn, over the ten sets of Table 4 (photos as used, i.e. cut by the MoGe loader), one photo per place, places taken in a rule-fixed ra… |
| L544.2 | C | 40 |  | S7 check: number of further photos into which a fault was planted (the measured depth shifted up or down, either uniformly or more for near things), four per set over the ten sets of Table 4; count. |
| L544.3 | C | 80 | L544.1 | Same 80 photos without a planted fault (S7) as L544.1. |
| L544.8 | R | ≤ .07 |  | Upper bound, holding on every one of the ten sets of Table 4: the share of the set's place part c_place (Table 4, unknown camera) that a sideways (left/right) misfit of the measured depth against the photo would produce … |
| L544.11 | C | 26 |  | S7 procedure: number of drawings that each of the five agents judged. Five agents together make up one reader; count. |
| L544.w1 | C | 4 |  | S7: number of photos with a planted fault per set ('four per set'); count. |
| L544.w2 | C | 2 |  | S7: number of readers, who judged each drawing independently; count. |
| L544.w3 | C | 5 |  | S7: number of agents (one model family) that together make up one reader; count. |
| L544.w4 | C | 10 |  | S7: number of made-up control pictures mixed in among the drawings; count. |
| L544.w5 | C | 2 |  | S7: number of the 10 made-up pictures that contained a fault; count. |
| L544.w6 | C | 10 |  | S7: number of the 10 made-up pictures that each of the two readers judged rightly ('both readers judged all ten rightly'); count per reader. |
| L544.w7 | C | 0 |  | S7: number of persons (humans) who looked at the drawings, as far as the project records show ('no person'); count. |
| L546.1 | C | 2 |  | Trial readings made before the S7 rules were written, on other photos of DDAD (not the S7 photos): number of planted size-1 faults that the readers found; count. |
| L546.2 | C | 9 |  | The same DDAD trial readings (before the S7 rules): total number of planted size-1 faults (the denominator of '2 of 9'); count. |
| L546.4 | C | 3 |  | The same RELLIS-3D trial (agent who built the check, before the S7 rules): number of planted faults in the trial photos; count. |
| L546.5 | C | 3 |  | The same RELLIS-3D trial: number of trial photos without a planted fault that the agent called wrong; count. |
| L546.6 | C | 5 |  | The same RELLIS-3D trial: number of trial photos without a planted fault; count. |
| L546.7 | C | ~2.5 |  | Trial looks at NYUv2 photos before the S7 rules: approximate amount, in pixels of the photo as used (640 wide), by which the outlines of the measured depth lay inside the things on all sides (an inward offset); measured … |
| L546.w1 | C | 0 |  | Trial readings on other RELLIS-3D photos (before the S7 rules), by the agent who built the check: number of the 3 planted faults that it found ('none of 3'); count. |
| L548.w1 | C | 4 | L544.w1 | S7: number of planted faults per set; count. |
| L548.w2 | C | 2 |  | S7: number of planted faults of size 1 per set; count. |
| L548.w3 | C | 2 |  | S7: number of planted faults of double size per set; count. |
| L548.w4 | C | 2 | L544.w2 | S7: number of readers. |
| L548.w5 | A | 8 |  | Readings of planted faults per set = 2 readers x 4 planted faults = 8. |
| L548.w6 | A | 4 |  | Readings per set and fault size = 2 readers x 2 planted faults of that size = 4. |
| L548.w7 | C | 8 |  | S7: number of exact (fault-free) made-up control pictures; count. |
| L550.1 | A | 4 | L548.w6 | Table S4 caption: readings per set and fault size = 2 planted photos x 2 readers = 4. |
| L550.w1 | C | 2 | L548.w2 | Table S4 caption: number of planted photos per set and fault size ('two photos'); count. |
| L550.w2 | C | 2 | L544.w2 | Table S4 caption: number of readers ('two readers'). |
| L554.1 | C | 5 |  | Table S4, NYUv2: number of photos without a planted fault onto which the measured depth was drawn in S7 (photos as cut by the MoGe loader, 640 px wide), one photo per place, places in the rule-fixed random order; count. |
| L554.2 | C | 5 |  | Table S4, NYUv2: of the 5 drawn photos without a planted fault, number called right by both readers (two independent readers, each made of five agents x 26 drawings); count. |
| L554.3 | C | 0 |  | Table S4, NYUv2: of the 5 drawn photos without a planted fault, number called 'cannot say' by both readers; count. |
| L554.4 | C | 0 |  | Table S4, NYUv2: of the 5 drawn photos without a planted fault, number called wrong by both readers; count. |
| L554.5 | C | 0 |  | Table S4, NYUv2: of the 5 drawn photos without a planted fault, number called wrong by one reader and 'cannot say' by the other; count. |
| L554.6 | C | 4 |  | Table S4, NYUv2: number of readings, out of 4 (2 photos with a planted size-1 fault of 9.6 px x 2 readers), in which the reader called the photo wrong and named the planted side within 45 degrees (fault found); count. |
| L554.7 | C | 4 |  | Table S4, NYUv2: number of readings, out of 4 (2 photos with a planted double-size fault, 2 x 9.6 px, x 2 readers), in which the fault was found (photo called wrong, planted side named within 45 degrees); count. |
| L554.9 | R | 55 |  | Table S4, NYUv2: size in pixels (photo as used, 640 wide) of an up-or-down misfit of the measured depth against the photo, differing from place to place, that would by itself give NYUv2's Table 4 truth scatter (unknown c… |
| L555.1 | C | 5 |  | Table S4, iBims-1: number of photos without a planted fault onto which the measured depth was drawn in S7 (640 px wide as used), one photo per place (each iBims-1 photo is its own place), rule-fixed random order; count. |
| L555.2 | C | 5 |  | Table S4, iBims-1: of the 5 drawn photos without a planted fault, number called right by both readers; count. |
| L555.3 | C | 0 |  | Table S4, iBims-1: of the 5 drawn photos without a planted fault, number called 'cannot say' by both readers; count. |
| L555.4 | C | 0 |  | Table S4, iBims-1: of the 5 drawn photos without a planted fault, number called wrong by both readers; count. |
| L555.5 | C | 0 |  | Table S4, iBims-1: of the 5 drawn photos without a planted fault, number called wrong by one reader and 'cannot say' by the other; count. |
| L555.6 | C | 4 |  | Table S4, iBims-1: number of readings, out of 4 (2 photos with a planted size-1 fault of 9.6 px x 2 readers), in which the fault was found (photo called wrong, planted side named within 45 degrees); count. |
| L555.7 | C | 4 |  | Table S4, iBims-1: number of readings, out of 4 (2 photos with a planted double-size fault x 2 readers), in which the fault was found; count. |
| L555.9 | R | ≥ 96 |  | Table S4, iBims-1: size in pixels (photo as used, 640 wide) of an up-or-down misfit of the measured depth, differing from place to place, that would by itself give iBims-1's Table 4 truth scatter (unknown camera, .129 ln… |
| L556.1 | C | 5 |  | Table S4, DIODE: number of photos without a planted fault onto which the measured depth was drawn in S7 (photos as used, about 1,024 px wide), one photo per place (a place is one scan), rule-fixed random order; count. |
| L556.2 | C | 5 |  | Table S4, DIODE: of the 5 drawn photos without a planted fault, number called right by both readers; count. |
| L556.3 | C | 0 |  | Table S4, DIODE: of the 5 drawn photos without a planted fault, number called 'cannot say' by both readers; count. |
| L556.4 | C | 0 |  | Table S4, DIODE: of the 5 drawn photos without a planted fault, number called wrong by both readers; count. |
| L556.5 | C | 0 |  | Table S4, DIODE: of the 5 drawn photos without a planted fault, number called wrong by one reader and 'cannot say' by the other; count. |
| L556.6 | C | 4 |  | Table S4, DIODE: number of readings, out of 4 (2 photos with a planted size-1 fault of 15.4 px x 2 readers), in which the fault was found; count. |
| L556.7 | C | 4 |  | Table S4, DIODE: number of readings, out of 4 (2 photos with a planted double-size fault x 2 readers), in which the fault was found; count. |
| L556.9 | R | ≥ 96 |  | Table S4, DIODE: size in pixels (photo as used) of an up-or-down misfit of the measured depth, differing from place to place, that would by itself give DIODE's Table 4 truth scatter (unknown camera, .047 ln units RMS ove… |
| L557.1 | C | 13 |  | Table S4, KITTI: number of photos without a planted fault onto which the measured depth was drawn in S7 (750 px wide as used), one photo per place (drive), rule-fixed random order; count. |
| L557.2 | C | 13 |  | Table S4, KITTI: of the 13 drawn photos without a planted fault, number called right by both readers; count. |
| L557.3 | C | 0 |  | Table S4, KITTI: of the 13 drawn photos without a planted fault, number called 'cannot say' by both readers; count. |
| L557.4 | C | 0 |  | Table S4, KITTI: of the 13 drawn photos without a planted fault, number called wrong by both readers; count. |
| L557.5 | C | 0 |  | Table S4, KITTI: of the 13 drawn photos without a planted fault, number called wrong by one reader and 'cannot say' by the other; count. |
| L557.6 | C | 2 |  | Table S4, KITTI: number of readings, out of 4 (2 photos with a planted size-1 fault of 5.9 px x 2 readers), in which the fault was found (photo called wrong, planted side within 45 degrees); count. |
| L557.7 | C | 4 |  | Table S4, KITTI: number of readings, out of 4 (2 photos with a planted double-size fault, 11.8 px, x 2 readers), in which the fault was found; count. |
| L557.9 | R | 5.9 |  | Table S4, KITTI: size in pixels (photo as used, 750 wide) of an up-or-down misfit of the measured depth, differing from place to place, that would by itself give KITTI's Table 4 truth scatter (unknown camera, .046 ln uni… |
| L558.1 | C | 13 |  | Table S4, DDAD: number of photos without a planted fault onto which the measured depth was drawn in S7 (about 1,022-1,024 px wide as used), one photo per place (blocks of 80 frame numbers), rule-fixed random order; count… |
| L558.2 | C | 13 |  | Table S4, DDAD: of the 13 drawn photos without a planted fault, number called right by both readers; count. |
| L558.3 | C | 0 |  | Table S4, DDAD: of the 13 drawn photos without a planted fault, number called 'cannot say' by both readers; count. |
| L558.4 | C | 0 |  | Table S4, DDAD: of the 13 drawn photos without a planted fault, number called wrong by both readers; count. |
| L558.5 | C | 0 |  | Table S4, DDAD: of the 13 drawn photos without a planted fault, number called wrong by one reader and 'cannot say' by the other; count. |
| L558.6 | C | 2 |  | Table S4, DDAD: number of readings, out of 4 (2 photos with a planted size-1 fault of 5.5 px x 2 readers), in which the fault was found; count. |
| L558.7 | C | 3 |  | Table S4, DDAD: number of readings, out of 4 (2 photos with a planted double-size fault, 11 px, x 2 readers), in which the fault was found; count. |
| L558.9 | R | 5.5 |  | Table S4, DDAD: size in pixels (photo as used) of an up-or-down misfit of the measured depth, differing from place to place, that would by itself give DDAD's Table 4 truth scatter (unknown camera, .034 ln units RMS over … |
| L559.1 | C | 13 |  | Table S4, RELLIS-3D: number of photos without a planted fault onto which the measured depth (laser points corrected by the authors for vehicle motion) was drawn in S7, one photo per place, rule-fixed random order; count. |
| L559.2 | C | 2 |  | Table S4, RELLIS-3D: of the 13 drawn photos without a planted fault, number called right by both readers; count. |
| L559.3 | C | 6 |  | Table S4, RELLIS-3D: of the 13 drawn photos without a planted fault, number called 'cannot say' by both readers; count. |
| L559.4 | C | 3 |  | Table S4, RELLIS-3D: of the 13 drawn photos without a planted fault, number called wrong by both readers (answers as given, slips not reclassified); count. |
| L559.5 | C | 2 |  | Table S4, RELLIS-3D: of the 13 drawn photos without a planted fault, number called wrong by one reader and 'cannot say' by the other; count. |
| L559.6 | C | 0 |  | Table S4, RELLIS-3D: number of readings, out of 4 (2 photos with a planted size-1 fault of 8.5 px x 2 readers), in which the fault was found; count. |
| L559.7 | C | 2 |  | Table S4, RELLIS-3D: number of readings, out of 4 (2 photos with a planted double-size fault, 17 px, x 2 readers), in which the fault was found; count. |
| L559.9 | R | 8.5 |  | Table S4, RELLIS-3D: size in pixels (photo as used) of an up-or-down misfit of the measured depth, differing from place to place, that would by itself give RELLIS-3D's Table 4 truth scatter (unknown camera, .039 ln units… |
| L560.1 | C | 10 |  | Table S4, ETH3D: number of photos without a planted fault onto which the measured depth was drawn in S7, one photo per place (scene), rule-fixed random order; count. |
| L560.2 | C | 10 |  | Table S4, ETH3D: of the 10 drawn photos without a planted fault, number called right by both readers; count. |
| L560.3 | C | 0 |  | Table S4, ETH3D: of the 10 drawn photos without a planted fault, number called 'cannot say' by both readers; count. |
| L560.4 | C | 0 |  | Table S4, ETH3D: of the 10 drawn photos without a planted fault, number called wrong by both readers; count. |
| L560.5 | C | 0 |  | Table S4, ETH3D: of the 10 drawn photos without a planted fault, number called wrong by one reader and 'cannot say' by the other; count. |
| L560.6 | C | 2 |  | Table S4, ETH3D: number of readings, out of 4 (2 photos with a planted size-1 fault of 15.4 px x 2 readers), in which the fault was found; count. |
| L560.7 | C | 3 |  | Table S4, ETH3D: number of readings, out of 4 (2 photos with a planted double-size fault x 2 readers), in which the fault was found; count. |
| L560.9 | R | 36 |  | Table S4, ETH3D: size in pixels (photo as used) of an up-or-down misfit of the measured depth, differing from place to place, that would by itself give ETH3D's Table 4 truth scatter (unknown camera, .041 ln units RMS ove… |
| L561.1 | C | 7 |  | Table S4, HAMMER: number of photos without a planted fault onto which the measured depth was drawn in S7, one photo per place, rule-fixed random order; count. |
| L561.2 | C | 5 |  | Table S4, HAMMER: of the 7 drawn photos without a planted fault, number called right by both readers; count. |
| L561.3 | C | 2 |  | Table S4, HAMMER: of the 7 drawn photos without a planted fault, number called 'cannot say' by both readers; count. |
| L561.4 | C | 0 |  | Table S4, HAMMER: of the 7 drawn photos without a planted fault, number called wrong by both readers; count. |
| L561.5 | C | 0 |  | Table S4, HAMMER: of the 7 drawn photos without a planted fault, number called wrong by one reader and 'cannot say' by the other; count. |
| L561.6 | C | 2 |  | Table S4, HAMMER: number of readings, out of 4 (2 photos with a planted size-1 fault of 15.3 px x 2 readers), in which the fault was found; count. |
| L561.7 | C | 4 |  | Table S4, HAMMER: number of readings, out of 4 (2 photos with a planted double-size fault x 2 readers), in which the fault was found; count. |
| L561.9 | R | ≥ 96 |  | Table S4, HAMMER: size in pixels (photo as used) of an up-or-down misfit of the measured depth, differing from place to place, that would by itself give HAMMER's Table 4 truth scatter (unknown camera, .149 ln units RMS o… |
| L562.1 | C | 5 |  | Table S4, ZEDD: number of photos without a planted fault onto which the measured depth was drawn in S7, one photo per place, rule-fixed random order; count. |
| L562.2 | C | 4 |  | Table S4, ZEDD: of the 5 drawn photos without a planted fault, number called right by both readers; count. |
| L562.3 | C | 1 |  | Table S4, ZEDD: of the 5 drawn photos without a planted fault, number called 'cannot say' by both readers; count. |
| L562.4 | C | 0 |  | Table S4, ZEDD: of the 5 drawn photos without a planted fault, number called wrong by both readers; count. |
| L562.5 | C | 0 |  | Table S4, ZEDD: of the 5 drawn photos without a planted fault, number called wrong by one reader and 'cannot say' by the other; count. |
| L562.6 | C | 2 |  | Table S4, ZEDD: number of readings, out of 4 (2 photos with a planted size-1 fault of 15.4 px x 2 readers), in which the fault was found; count. |
| L562.7 | C | 3 |  | Table S4, ZEDD: number of readings, out of 4 (2 photos with a planted double-size fault x 2 readers), in which the fault was found; count. |
| L562.9 | R | ≥ 96 |  | Table S4, ZEDD: size in pixels (photo as used) of an up-or-down misfit of the measured depth, differing from place to place, that would by itself give ZEDD's Table 4 truth scatter (unknown camera, .286 ln units RMS over … |
| L563.1 | C | 4 |  | Table S4, FIORD: number of photos without a planted fault onto which the measured depth (photos fitted to the laser scan by the authors) was drawn in S7, one photo per place, rule-fixed random order; count. |
| L563.2 | C | 3 |  | Table S4, FIORD: of the 4 drawn photos without a planted fault, number called right by both readers; count. |
| L563.3 | C | 0 |  | Table S4, FIORD: of the 4 drawn photos without a planted fault, number called 'cannot say' by both readers; count. |
| L563.4 | C | 1 |  | Table S4, FIORD: of the 4 drawn photos without a planted fault, number called wrong by both readers; count. |
| L563.5 | C | 0 |  | Table S4, FIORD: of the 4 drawn photos without a planted fault, number called wrong by one reader and 'cannot say' by the other; count. |
| L563.6 | C | 2 |  | Table S4, FIORD: number of readings, out of 4 (2 photos with a planted size-1 fault of 15.4 px x 2 readers), in which the fault was found; count. |
| L563.7 | C | 4 |  | Table S4, FIORD: number of readings, out of 4 (2 photos with a planted double-size fault x 2 readers), in which the fault was found; count. |
| L563.9 | R | 50 |  | Table S4, FIORD: size in pixels (photo as used) of an up-or-down misfit of the measured depth, differing from place to place, that would by itself give FIORD's Table 4 truth scatter (unknown camera, .076 ln units RMS ove… |
| L566.1 | C | 3 | L559.4 | RELLIS-3D, S7: number of the 13 drawn photos without a planted fault in which both readers saw the measured depth beside the things (called wrong by both); count. |
| L566.2 | C | 13 | L559.1 | RELLIS-3D, S7: number of drawn photos without a planted fault. |
| L566.3 | C | ~6 |  | RELLIS-3D, S7: approximate size, in pixels, of the misfit noted for the first of the two photos called wrong by both readers with a left or up-and-left offset (about 6 px); readers' estimate. |
| L566.4 | C | 7 |  | RELLIS-3D, S7: approximate size, in pixels, of the misfit noted for the second of those two photos (about 7 px, left or up and left); readers' estimate. |
| L566.5 | C | ~19 |  | RELLIS-3D, S7: approximate downward misfit, in pixels, noted by the readers in the third photo called wrong by both (the photo with the agent slip described in 'Slips'); readers' estimate. |
| L566.6 | R | 8.5 | L559.9 | RELLIS-3D 'Misfit that matters' (Table S4): up-or-down misfit in pixels that would alone give the Table 4 truth scatter of RELLIS-3D. |
| L566.7 | C | 19 | L566.5 | Same 19-pixel misfit photo on RELLIS-3D. |
| L566.8 | R | .31 |  | RELLIS-3D, S7: share of the set's place part (c_place = .35, Table 4, unknown camera) that the up-or-down misfit seen by both readers would give by itself, recomputed without the photo with the ~19-px misfit (the slip ph… |
| L566.10 | C | 5 |  | FIORD, S7: approximate misfit, in pixels (to the left), noted by both readers in the one photo without a planted fault that both called wrong; readers' estimate. |
| L566.11 | C | ~10 |  | FIORD, S7: approximate leftward move, in pixels, that both readers saw in a photo where an upward fault had been planted (same building); readers' estimate of an unplanted offset. |
| L566.w1 | C | 7 |  | Number of the ten sets of Table S4 whose S7 outcome is 'cannot be judged' (KITTI, DDAD, RELLIS-3D, ETH3D, HAMMER, ZEDD, FIORD); count. |
| L566.w2 | C | 2 |  | RELLIS-3D, S7: number of the 3 photos called wrong by both readers in which the depth lay about 6 and 7 px to the left or up and left; count. |
| L566.w3 | C | 1 |  | RELLIS-3D, S7: number of the 3 photos called wrong by both readers with a downward offset of about 19 px; count. |
| L566.w4 | C | 1 |  | RELLIS-3D, S7: number of the 4 planted faults that each reader found ('each found only one of four'); count per reader. |
| L566.w5 | C | 1 | L563.4 | FIORD, S7: number of the 4 drawn photos without a planted fault that both readers called wrong (depth about 5 px to the left); count. |
| L566.w6 | C | 4 | L563.1 | FIORD, S7: number of drawn photos without a planted fault. |
| L568.1 | C | 5 | L554.2 | S7: on each of NYUv2, iBims-1 and DIODE, number of drawn photos without a planted fault that both readers called right (the depth lies on the photo); count per set. |
| L568.2 | C | 5 | L554.1 | S7: on each of NYUv2, iBims-1 and DIODE, number of drawn photos (= places) without a planted fault; count per set. |
| L568.3 | R | .16 |  | NYUv2: distance in metres by which the camera would have to be placed wrongly along the viewing direction, by a different amount at each place, for the resulting error of the measured depth to give, by itself, NYUv2's Ta… |
| L568.4 | R | .17 |  | DIODE: distance in metres by which the camera would have to be placed wrongly along the viewing direction, differing per place, for the resulting error of the measured depth to give, by itself, DIODE's Table 4 truth scat… |
| L568.5 | R | .33 |  | iBims-1: distance in metres by which the camera would have to be placed wrongly along the viewing direction, differing per place, for the resulting error of the measured depth to give, by itself, iBims-1's Table 4 truth … |
| L568.w1 | C | 4 |  | S7: on each of NYUv2, iBims-1 and DIODE, number of the 4 planted faults found by each of the two readers ('found all planted faults', i.e. 8 of 8 readings per set); count. |
| L570.1 | C | 54 |  | Simulation run before the S7 photos were drawn: share of simulated cases (made-up answers of 'careful readers') in which a set without any misfit gets the outcome 'fits' under the S7 decision rule, with 13 photos per set… |
| L570.3 | C | 70 |  | The same simulation: share of simulated cases in which a set without any misfit gets 'fits' under the S7 rule, with 5 photos per set; %. |
| L570.6 | C | 20 |  | The same simulation: share of simulated cases in which a set of 5 photos with a quarter of its places off by double size still gets 'fits' under the S7 rule; %. |
| L570.w1 | C | 4 | L544.w1 | S7: number of planted faults per set ('four planted faults per set'). |
| L572.1 | C | 123 |  | S7: number of the 130 drawings (80 photos without and 40 with a planted fault, plus 10 made-up pictures) on which the two readers gave the same verdict; count. |
| L572.2 | C | 130 |  | S7: number of drawings judged by each reader (80 + 40 + 10 made-up); count. |
| L572.3 | C | 40 | L544.2 | S7: number of planted faults. |
| L572.4 | C | 8, |  | S7: number of the 40 planted faults that both readers missed (neither called the photo wrong with the planted side within 45 degrees); count. |
| L572.5 | C | 5 |  | S7: number of the 40 planted faults missed by exactly one of the two readers; count. |
| L572.6 | C | 20 |  | S7: number of the 40 planted faults that moved all of the measured depth alike (a uniform up/down shift); the rest moved near things more; count. |
| L572.7 | C | 14 |  | S7: number of the 20 uniform-shift planted faults found by one reader (the one with fewer); count. |
| L572.8 | C | 15 |  | S7: number of the 20 uniform-shift planted faults found by the other reader; count. |
| L572.9 | R | .98 |  | S7: for one reader, the median, over the uniform-shift planted faults that this reader found, of (shift size noted by the reader, in pixels) / (planted shift size, in pixels); ratio. |
| L572.10 | R | 1.00 |  | S7: the same median ratio of noted to planted shift size for the other reader; ratio. |
| L572.11 | C | 4 |  | S7: upward shift, in pixels, of the measured depth of NYUv2 that the S7 edge-alignment program (it lays the outlines of the depth on the edges of the photo; it can only take away 'fits') finds on the S7 NYUv2 photos; mea… |
| L572.13 | C | 3 |  | S7: largest shift, in pixels, that the same edge-alignment program finds on the other sets it can read (all 3 px or less); measured offset, upper bound. |
| L574.1 | C | 2 |  | RELLIS-3D, S7: number of photos without a planted fault called wrong by both readers when both slip answers are taken as 'cannot say'; count. |
| L574.2 | C | 3 | L559.4 | RELLIS-3D, S7: number of photos called wrong by both readers as answered (Table S4). |
| L574.w1 | C | 1 |  | S7 slips: number of agents that lost part of their memory while judging (a RELLIS-3D photo); count. |
| L574.w2 | C | 10 |  | S7: number of the ten sets whose outcome stays the same when both slip answers are taken as 'cannot say'; count. |
| L574.w3 | C | 4 |  | S7 slips: number of drawings for which agents made cut-outs brighter; count. |
| L574.w4 | C | 0 |  | S7 slips: number of answers changed because of the slips (brighter cut-outs, answer written before opening the next drawing); count. |

### G13_test_not_run (113 rows)

| id | kind | printed | dup of | description |
|---|---|---|---|---|
| L16.16 | C | 3 | L182.1 | Number of the 4 trial scenes (1 Wanderland walk, 3 MAN TruckScenes) in which two readers judged that the published laser points, drawn into the photos with the published camera places and times, lay beside near things. T… |
| L16.17 | C | 4 | L182.2 | Number of trial scenes opened and drawn: 1 Wanderland walk and 3 TruckScenes scenes. Count. |
| L20.w1 | C | 4 | L182.2 | Number of scenes opened for the trial of section 5.2 (1 Wanderland walk, 3 TruckScenes scenes). Count. |
| L42.w1 | C | 4 | L182.2 | Number of trial scenes in which the published laser points were inspected (1 Wanderland, 3 TruckScenes). Count. |
| L133.1 | C | 104 |  | Number of Wanderland [15] scene groups that the unregistered plan (23 December 2026) would have used as places. Per the HTML comment, a group is a set of scenes recorded without a gap of more than 60 minutes. |
| L133.2 | C | 75 |  | Number of MAN TruckScenes [16] places in the unregistered plan. |
| L133.w1 | C | 0 |  | Number of model papers we could read (the five papers [10] to [14]: MoGe-2, MetricAnything, FoundationGeo-1.1, UniDepthV2, UniK3D) that name Wanderland or MAN TruckScenes. Per the HTML comment, found by text search of th… |
| L137.w1 | C | 0 |  | Number of depth models run on (shown) the Wanderland and MAN TruckScenes photos of the planned test. |
| L182.1 | C | 3 |  | Count of the 4 trial scenes (1 Wanderland walking scene, 3 MAN TruckScenes scenes; opened only for a laser check, never scored) in which the readers judged the published laser (lidar) points, projected into the photos wi… |
| L182.2 | C | 4 |  | Number of scenes opened for the trial laser check: 1 Wanderland walking scene + 3 MAN TruckScenes scenes (count of scenes). |
| L182.w1 | C | 0 |  | Number of depth models that we (the authors) ran on photos of the Wanderland and MAN TruckScenes trial scenes ('We have shown these photos to no depth model'), from our run records. Count = 0. |
| L185.1 | C | 7 |  | Number of the 9 drawn photos (3 Wanderland, 6 truck front photos) on which both readers called the published laser points misaligned (lying beside the things). Count of photos. |
| L185.2 | C | 9 | L185.w2 | Number of drawn photos (denominator of 7 of 9). |
| L185.3 | C | 6 |  | Offset tolerance in pixels, at a photo width of 816 px, below which the two close-call photos would have been called right. That is, the largest offset between the projected laser points and the object edges in those two… |
| L185.4 | C | 816 |  | Width in pixels of the drawn photos that the readers judged (the frame of reference for the 6 px tolerance). |
| L185.w1 | C | 4 | L182.2 | Number of trial scenes on whose photos the published laser points were drawn (count). |
| L185.w2 | C | 9 |  | Number of photos on which the published laser points were drawn for the readers: 3 Wanderland photos of one walk + both front-camera photos of each of 3 truck scenes (3 + 3x2 = 9). Count of photos. |
| L185.w3 | C | 3 |  | Number of Wanderland photos (all from one walk) on which the laser points were drawn (count). |
| L185.w4 | C | 2 |  | Number of photos drawn per truck scene: both front-camera photos (count per scene). |
| L185.w5 | C | 3 | L194.1 | Number of MAN TruckScenes trial scenes whose photos were drawn (count). |
| L185.w7 | C | 9 |  | Number of the 9 drawn photos on which the two blinded readers gave the same call (laser beside the things: yes/no). Agreement count = 9 of 9. |
| L185.w8 | C | 3 |  | Number of the 3 Wanderland photos called misaligned by the readers (all three). |
| L185.w9 | C | 4 |  | Number of truck front photos called misaligned by the readers: both front photos of 2 truck scenes = 4. |
| L185.w10 | C | 2 |  | Number of truck scenes whose photos were called misaligned (of 3). |
| L185.w11 | C | 2 |  | Number of the 7 photos called misaligned that were close calls: photos that a reader accepting a laser-to-object offset of 6 pixels at a photo width of 816 pixels would have called right (count). |
| L185.w12 | C | 0 |  | Number of human (non-agent) checks of the laser drawings recorded ('As far as our records show, no person has checked the drawings'). Count = 0. |
| L187.1 | C | .019 | L194.8 | Effect on the published depth of the third truck scene (the one both readers saw as fine), in ln units, too far: ln(published laser depth / corrected depth) > 0. It is the largest of the 3 truck scenes and comes from the… |
| L187.2 | C | 7 | L185.1 | Photos called misaligned by both readers. |
| L187.3 | C | 9 | L185.w2 | Photos drawn. |
| L187.4 | C | ≤ .005 | L195.12 | Upper bound on the effect of the late truck photo (capture delay) on the published depth of a place, in ln units, either sign. |
| L187.w1 | C | 2 |  | Number of drawn photos on which both readers saw nothing wrong: the two front photos of the third truck scene (= 9 - 7). |
| L189.2 | A | .02 |  | Input of the arithmetic claim with L189.3: a depth shift of .02 in ln units corresponds to a factor exp(.02) = 1.0202, about 2%. |
| L189.3 | A | 2 |  | Arithmetic check: exp(.02) - 1 = .0202, so .02 ln units is about 2% (unit %). |
| L193.1 | C | 1 |  | Number of Wanderland scenes in the trial (count of scenes). |
| L193.2 | C | ~6 |  | Estimated displacement, in cm, of the Wanderland camera's optical centre (lens) from its published position in the one trial scene. The shift is constant in the scanner frame and was fitted by agents from the photos and … |
| L193.3 | C | 5.5 |  | Lower end of the range of the fitted Wanderland lens displacement over our separate readings or fits, in cm. |
| L193.4 | C | 6.8 |  | Upper end of the range of the fitted Wanderland lens displacement over our separate readings or fits, in cm. |
| L193.5 | C | .027 |  | Lower end of the effect of the fitted lens shift on the published (laser) depth of the Wanderland trial scene, averaged over the 3 trial photos, in ln units. Direction is too near: ln(published/corrected) < 0, printed as… |
| L193.6 | C | .037 |  | Upper end of the same range: effect of the lens shift on the published depth, mean over the 3 Wanderland trial photos, too near, ln units (over readings and both measures). |
| L193.7 | C | .045 |  | Lower end of the effect of the lens shift on the published depth, mean over the 3 Wanderland trial photos, too near, in ln units. Measured by the plan's own program, which reads the depth from a small plane fitted throug… |
| L193.8 | C | .058 |  | Upper end of the same effect by the plan's measure (small plane through the nearest laser points), mean over the 3 Wanderland trial photos, too near, ln units. |
| L193.9 | C | .016 |  | Lower end of the effect of the fitted lens shift on the published depth, averaged over other photos of the same Wanderland walk (not the 3 trial photos), too near, in ln units (over readings and the two caption measures)… |
| L193.10 | C | .027 |  | Upper end of the same effect averaged over other photos of the walk, too near, ln units. |
| L193.11 | C | .015 |  | One end of the range over single Wanderland photos of the lens-shift effect on the published depth: .015 too far, i.e. ln(published/corrected) = +.015. |
| L193.12 | C | .16 |  | Other end of the range over single Wanderland photos: .16 too near, i.e. ln(published/corrected) = -.16. The photo taken at rest is the least certain. |
| L194.1 | C | 3 |  | Number of MAN TruckScenes scenes in the trial (count of scenes). |
| L194.2 | C | ~4 |  | Lower end of the summary estimate of how far the projected laser points lie too low in the photos of the 3 MAN TruckScenes trial scenes, in cm (about 4 to 5 cm). From point pairs read by eye by an agent, paint on the roa… |
| L194.3 | C | 5 |  | Upper end of the summary estimate of the truck laser height offset (too low), in cm. |
| L194.4 | C | 1.9 |  | Lowest of all readings of the truck laser height offset (too low), over readings and scenes, in cm. |
| L194.5 | C | 8 |  | Highest of all readings of the truck laser height offset (too low), in cm. |
| L194.6 | C | ~.2 |  | Alternative fit for the truck misalignment: a camera tilt of about .2 degrees fits the point pairs as well as a laser height offset does (degrees). |
| L194.7 | C | .010 |  | Lower end of the effect on the published depth per truck scene if the laser lies 4.4 cm too low, in ln units. Direction is too far: ln(published/corrected) > 0. The range is over the 3 scenes, middle-value measure (media… |
| L194.8 | C | .019 |  | Upper end of the per-scene effect on the published truck depth if the laser lies 4.4 cm too low, too far, ln units, middle-value measure. This is the largest of the 3 scenes (the third truck scene, per L187). |
| L194.9 | C | 4.4 |  | Laser height offset (cm, too low) assumed in computing the truck depth effects in this cell. Presumably the fitted central value of the offset. |
| L194.10 | C | .005 |  | Lower end of the per-scene truck depth effect (laser 4.4 cm too low), too far, in ln units, measured as the pull on the median log error of a model whose per-pixel log errors scatter by 10% inside a photo. |
| L194.11 | C | .014 |  | Upper end of the per-scene truck depth effect (laser 4.4 cm too low), too far, ln units, measured as the pull on a model with 10% within-photo scatter. |
| L194.13 | C | .008 |  | Lower end of the per-scene effect on the published truck depth if the camera is instead tilted by .2 degrees, too far, in ln units (range over the 3 scenes). |
| L194.14 | C | .015 |  | Upper end of the per-scene effect on the published truck depth if the camera is tilted by .2 degrees, too far, ln units. |
| L194.15 | C | .2 | L194.6 | Camera tilt (degrees) assumed in the alternative truck depth effect. |
| L194.w1 | C | 1 |  | Number of the 3 truck scenes in which the point pairs alone give no sure estimate of the laser offset. |
| L194.w2 | C | 1 |  | Number of truck photos whose evidence speaks against the height-offset explanation, favouring the tilt. |
| L195.1 | C | 3 | L194.1 | Number of truck trial scenes (the same 3). |
| L195.2 | C | 0, |  | Estimated delay of photo capture after its time stamp for truck trial scene 1, in ms (point estimate). |
| L195.3 | C | 20 |  | Estimated delay of photo capture after its time stamp for truck trial scene 2, in ms (point estimate). |
| L195.4 | C | 30 |  | Estimated delay of photo capture after its time stamp for truck trial scene 3, in ms (point estimate). |
| L195.5 | C | −1 |  | Lower end of the range of the delay estimate for truck scene 1 over readings and cameras, in ms. |
| L195.6 | C | 2, |  | Upper end of the range of the delay estimate for truck scene 1, in ms. |
| L195.7 | C | 15 |  | Lower end of the range of the delay estimate for truck scene 2, in ms. |
| L195.8 | C | 23, |  | Upper end of the range of the delay estimate for truck scene 2, in ms. |
| L195.9 | C | 29 |  | Lower end of the range of the delay estimate for truck scene 3, in ms. |
| L195.10 | C | 47 |  | Upper end of the range of the delay estimate for truck scene 3, in ms. |
| L195.11 | C | ≤ 9 |  | Largest difference between the delay estimates of the two front cameras of the same truck scene, in ms ('alike, within 9 ms'). |
| L195.12 | C | ≤ .005 |  | Upper bound on the effect of the truck photo delay on the published depth of a place, in ln units, either sign. |
| L197.1 | C | ~10 |  | Estimated delay of the Wanderland walking photos after their time stamps, in ms (about 10 ms). |
| L197.2 | C | ~50 |  | Residual misalignment, in pixels, of the projected laser points at one place in the third Wanderland trial photo after every correction tried (lens shift, delay). |
| L197.w1 | C | 1 |  | Number of distinct trucks (vehicles) behind the 3 MAN TruckScenes trial scenes, from the dataset metadata [16]. |
| L197.w2 | C | 1 |  | Number of places (image regions) in the third Wanderland trial photo that stay misaligned after every correction tried. |
| L204.1 | C | ~1.5 |  | Share of made-up (simulated) trials, in %, in which the planned test would have been allowed to run even with a perfect repair of the laser fault. The full size of the repair counts as ruler error against the plan's tota… |
| L204.2 | C | .1 |  | Lower end of the range of that simulated share over the guessed inputs (chiefly the share of places that have the fault; the fewer, the higher), in %. |
| L204.3 | C | 8 |  | Upper end of the range of the simulated share of trials in which the test could run after a perfect repair, in %. |
| L204.4 | C | 125 |  | Number of MAN TruckScenes scenes set aside in the plan for checking the laser (never to be scored), from the plan's scene lists. They were not used to count how often the fault occurs. |
| L204.5 | C | 50 |  | Number of Wanderland walking scenes set aside in the plan for checking the laser (never to be scored), from the plan's scene lists. They were not used to count the fault. |
| L206.w1 | C | 0 | L182.w1 | Number of depth models run by us on the Wanderland and MAN TruckScenes photos. |
| L505.1 | C | 454 |  | Number of ETH3D photos in the seven-benchmark set (published per-photo results of [1], MoGe benchmark). In one baseline check, the published results of five models were averaged over all of them, locked scenes included. … |
| L505.w1 | C | 5 |  | Number of models whose published per-photo results were averaged over all 454 ETH3D photos in one baseline check. Count of models. |
| L505.w2 | C | 9 |  | Number of photos of the locked ETH3D scenes that older work, begun before the lock, had scored. Count of photos. |
| L505.w3 | C | 2 |  | Number of occasions ('Twice') on which averages of the older results that include those nine locked photos were seen: once in the work behind the last row of Table 6, once in a search of old records. |
| L505.w4 | C | 3 |  | Number of breaches of the lock rule, read strictly ('all three'): the 454-photo average and the two sightings. |
| L506.w1 | C | 2 |  | Number of the three runs (random starts) of the trained size network that were started before the winning setting had been chosen. Count of runs. |
| L508.w1 | C | 9 | L185.2 | Number of photos on which the published laser points were drawn in the trial: three photos of one Wanderland walk and both front photos of three MAN TruckScenes scenes. Count of photos. |
| L508.w2 | C | 4 | L182.2 | Number of scenes these nine photos come from (one walking scene, three truck scenes). Count. |
| L508.w4 | C | 7 | L185.1 | Number of the nine drawings on which the readers found the laser in the wrong place. Readers' calls; count of photos. |
| L508.w5 | C | 0 |  | Number of faults found in the project's own program that explain the laser shift, after the values of these photos were opened ('We found none'). |
| L508.w6 | C | 3 | L194.1 | Number of truck places (the trial scenes) that had left the lists before any measurement. Count. |
| L508.w7 | C | 3 |  | Number of walking (Wanderland) scenes that had left the lists before any measurement. Count. |
| L508.w8 | C | 1 |  | Number of choices of scenes for checking the laser that had been withdrawn before any measurement. Count. |
| L509.1 | C | ~1 | L509.6 | Odds, printed as 'about 1 chance in 8', that the planned claim would hold on both new sets. This is the rounded form of .13 (L509.6): the redrawing of old places with a ruler-error bound of .020. |
| L509.2 | C | 8 | L509.6 | Denominator of the odds 'about 1 chance in 8'. Same quantity as .13 (L509.6). |
| L509.3 | C | ~2 | L509.7 | Odds, printed as 'about 2 in 3', that the planned claim would be refuted on at least one of the two new sets. This is the rounded form of .68 (L509.7), at a ruler-error bound of .020. |
| L509.4 | C | 3 | L509.7 | Denominator of the odds 'about 2 in 3'. Same quantity as .68 (L509.7). |
| L509.6 | C | .13 |  | Estimated probability (share of simulated outcomes, 0 to 1) that the planned test's claim would hold on both new sets (Wanderland and MAN TruckScenes). The claim holds when, on each set, the lower 95% bound of the rank c… |
| L509.7 | C | .68 |  | Estimated probability that the planned claim would be refuted on at least one of the two new sets: on either set, the upper 95% bound of c or c_place, without ruler correction, falls below .25. Same redrawing of old plac… |
| L509.9 | C | .07 |  | Estimated probability that the planned claim would hold on both new sets, with the same definition and redrawing as .13 (L509.6) but a ruler-error bound of .025 in the correction. |
| L509.10 | C | .68 |  | Estimated probability that the planned claim would be refuted on at least one new set, with the same definition and redrawing as L509.7 but a ruler-error bound of .025. |
| L510.w1 | C | 9 |  | Number of possible reasons for a test that is not run that the texts, written in advance for every outcome, covered. Count. |
| L510.w2 | C | 2 |  | Number of reviews by other agents on whose advice parts of the paper were written after the halt. Count. |
| L511.w1 | C | 2 |  | Number of fresh agents who checked the findings on how photos are cut. Count. |
| L512.w1 | R | 3 |  | Number of benchmarks other than DIODE (ETH3D, iBims-1, DDAD) whose single omission makes the true-camera gain of the plain average of five models over MoGe-2 (10.0% [.6, 17.4]; published runs, cut photos, photos equal wi… |
| L512.w2 | C | 1 |  | Number of times ('once') the count for the missing 1% in DIODE's width (S6) was corrected. |
| L512.w3 | C | 3 |  | Number of the ten sets of Table 4 for which the later check of the measured depth (S7, Table S4) came out 'fits': NYUv2, iBims-1, DIODE. |
| L513.1 | C | 13 |  | Time in seconds between changing the rule for unclear cases in the test of Table 1 and putting it back, from the project's logs. |
| L513.2 | C | 30 |  | Number of the first ARKitScenes photos (out of 391) that could be placed for the test with many views of one scene. Count of photos. |
| L513.3 | C | 391 |  | Number of first ARKitScenes photos tried for the test with many views of one scene, before they were replaced by video frames. Count of photos. |

### G14a_records (95 rows)

| id | kind | printed | dup of | description |
|---|---|---|---|---|
| L49.1 | C | 51 | L312.1 | Number of ideas written down in the first round of the search for a method, whose reject rules were written before the tests. Count from the project's idea records. |
| L49.2 | C | 33 | L312.2 | Number of those 51 ideas that were tested cheaply. Count. |
| L49.3 | C | 76 | L320.1 | Number of ideas written down in the later search, which was not in the first plan. Count. |
| L49.4 | C | 23 | L320.2 | Number of tests started in the later search. Count. |
| L49.w1 | C | 0 |  | Number of the 33 tested first-round ideas that led to a method. None: per Table 6, 1 passed its first test and was dropped later. |
| L49.w2 | C | 1 |  | Number of the 23 later tests whose rules were not fixed before the test: the comparison with the true camera in section 5.5. So 22 of 23 had pre-fixed rules. Count from the experiment records. |
| L49.w3 | C | 0 |  | Number of the later-search ideas or tests that led to a method. Count. |
| L312.1 | C | 51 |  | Count from the project's idea records for the first idea round (reject rules written before the tests): number of written ideas = 51. |
| L312.2 | C | 33 |  | Count from the project's records: of the 51 first-round ideas, the number tested (cheaply) = 33. |
| L312.3 | C | 26 |  | Count from the project's records: of the 33 first-round tests, the number with recorded outcome 'rejected' = 26. |
| L312.4 | C | 5 |  | Count from the project's records: of the 33 first-round tests, the number with outcome 'unclear' = 5. |
| L312.5 | C | 1 |  | Count from the project's records: of the 33 first-round tests, the number whose test was not valid = 1. |
| L312.6 | C | 1 |  | Count from the project's records: of the 33 first-round tests, the number that passed the first test and were dropped later = 1. |
| L313.w1 | R | 2 |  | Attempt 'labels from many views of one scene': the number of the two halves of ETH3D (ten scenes, photos not turned or cut by the MoGe loader, camera unknown) on which the gain (cut in average /e/, %, positive = less err… |
| L313.w2 | C | 10 |  | Number of ETH3D scenes used in the many-view attempts of section 5.6 (and S2) = ten. |
| L314.1 | R | 1.6 | L314.2 | Same quantity as L314.2: on ARKitScenes video, the average /e/ with one size shared over all views of a scene was 1.6% larger than without sharing (= gain -1.6%). |
| L314.2 | R | −1.6 [−10.7, 4.3] |  | Gain (%, cut in average /e/; positive = less error) from sharing one size (scale) over all views of a scene, against the same predictions with per-view sizes. Data: ARKitScenes video, photos NOT turned or cut by the MoGe… |
| L314.3 | R | 23.8 [12.4, 35.8] |  | Gain (%, cut in average /e/; positive = less error) from sharing one size over all views of a scene, against per-view sizes. Data: the ten ETH3D scenes of sections 5.6/S2, photos not turned or cut by the MoGe loader, cam… |
| L314.w1 | C | 10 | L313.w2 | Number of ETH3D scenes on which the shared-size attempt was scored = ten. |
| L314.w2 | R | 5 |  | Attempt 'sharing one size over all views of a scene' on Argoverse 2 (photos not turned or cut by the loader, camera unknown): the ratio of the average /e/ with sharing to the average /e/ without sharing is about 5 ('abou… |
| L317.1 | R | 0 |  | Test 'Do narrow lenses explain the errors with known camera?': the number of the 5 models for which narrow lenses (long true focal lengths) were found to explain their size errors with the true camera = 0. It is also 0 w… |
| L317.2 | C | 5 |  | Number of models examined in the narrow-lens test = 5. |
| L318.w1 | R | 3 |  | Number of the three other sources of size in Table 7 that stopped at their first check = all 3. The sources are a person or door painted into the photo, a language-model comparison of two photos (run with two language mo… |
| L319.1 | C | 80 |  | Number of pilot cases examined for the tile-pasting idea = 80. |
| L319.w1 | C | 0 |  | Number of the 80 pilot cases in which a tile from another photo was found that agrees at its border and differs inside = none (0). The bar was 60%. |
| L320.1 | C | 76 |  | Number of ideas written down in the later search (not in the first plan) = 76. |
| L320.2 | C | 23 |  | Number of tests started in the later search = 23. |
| L320.3 | C | 5 |  | Later search: number of tests with recorded outcome 'rejected' = 5. |
| L320.4 | C | 1 |  | Later search: number of tests stopped at their gate = 1. |
| L320.5 | C | 3 |  | Later search: number of tests with outcome 'not shown' = 3. |
| L320.6 | C | 1 |  | Later search: number of tests that missed both their marks and give only a number (the S1 network) = 1. |
| L320.7 | C | 3 |  | Later search: number of tests that were not valid or not readable (including the pasted tile) = 3. |
| L320.8 | C | 5 |  | Later search: number of tests that met at least one mark = 5. |
| L320.9 | C | 3 |  | Later search: number of tests that describe without a mark = 3. |
| L320.10 | C | 2 |  | Later search: number of tests broken off unfinished = 2. |
| L320.w1 | C | 2 |  | Later search: of the 5 tests that met at least one mark, the number that missed most of their other marks = two. |
| L320.w2 | C | 5 |  | Later search: of the 5 tests that met at least one mark, the number that only explain something or opened a further test = all five. |
| L321.1 | C | 16 |  | Number of further ideas examined on stored predictions (along with a second look at older ones) = 16. |
| L321.2 | C | 14 |  | Of the 16 further ideas, the number dropped = 14. |
| L321.3 | C | 2 |  | Of the 16 further ideas, the number kept as questions = 2. |
| L321.w1 | C | 0 |  | Of the 16 further ideas, the number judged likely to give a better model = none (0). |
| L321.w2 | C | 5 |  | Number of corrections of MoGe-2's focal-length guess evaluated (calculated on stored predictions, not run) to steady MoGe-2 under zoom = five. All of them made it less steady. |
| L323.1 | C | 33 | L312.2 | Number of first-round tests (first row of Table 6) = 33. |
| L323.2 | R | .014 |  | Shift in the size error e (ln units; positive = too far) caused by reading the depth maps half a cell off in the shared program, on Argoverse 2. Every model appears .014 to .016 too far; this is the lower end of the rang… |
| L323.3 | R | .016 |  | Upper end (.016) of the range over models of the shift in e (ln units, positive = too far) on Argoverse 2 caused by the half-cell misreading of depth maps (see L323.2). |
| L323.4 | R | ~.005 |  | Shift in e (ln units, positive = too far) on ETH3D caused by the half-cell misreading of depth maps = about .005. |
| L323.5 | C | 43 |  | Number of tests that the project's records call killed or failed (mostly those of Tables 6 and 7), reviewed by another agent under rules fixed first = 43. |
| L323.6 | R | 31 |  | Of the 43 killed/failed tests, the number whose 95% interval lies wholly on the failing side of the test's own pre-set bar = 31. |
| L323.7 | A | 72 |  | Share 31/43 = 72.1%, printed as 72%. |
| L323.9 | C | 17 |  | Of the 31 tests with an interval wholly on the failing side, the number that tried a weaker stand-in for the idea (for example frozen features or a small network), as classified by the auditing agent = 17. |
| L323.10 | R | 31 | L323.6 | The same 31 tests as L323.6. |
| L323.11 | A | 14 |  | 31 - 17 = 14 tests (of 43) that speak against the idea itself. |
| L323.12 | C | 43 | L323.5 | The same 43 reviewed tests as L323.5. |
| L323.13 | A | 12 |  | 43 - 31 = 12 tests whose interval contains the bar or that have no interval. |
| L323.w1 | C | 4 |  | Number of the four averaged models (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L) whose published training lists include both ARKitScenes and Argoverse 2 = all four. |
| L323.w2 | C | 0.5 |  | Offset with which a shared program used by some of the 33 first-round tests read the depth maps = half a cell (pixel). |
| L323.w3 | C | 2 |  | Number of further tries reported in S5 that say nothing about depth from photos = two. |
| L327.1 | C | 51 | L312.1 | Number of first-round ideas = 51. |
| L327.2 | C | 279 |  | From the project's logs: the number of times the judging half was looked at = 279. The judging half is the half of the photos, split by scene, reserved for judging the 51 first-round ideas. |
| L327.3 | C | 147 |  | Of the 279 looks at the judging half, the number that were checks by a second agent = 147. |
| L327.4 | C | 15 |  | Probability (15%) that a written forecast for the larger size network gave to the outcome that occurred (failing the third condition). The forecast was made after the first score files existed but before the verdict was … |
| L327.5 | C | 35 |  | Probability that the same written forecast gave to a pass = 35%. |
| L329.w1 | C | 3 |  | Number of other sources asked for a second opinion on size = three. |
| L331.1 | C | 100 |  | Number of photos used to test the second-opinion sources in Table 7 = 100. |
| L331.w1 | C | 10 |  | Number of data sets that the 100 Table 7 photos come from = ten. |
| L335.1 | R | 55 |  | Painted ruler (a person or door painted into the photo by an image editor; final, repaired version): share (%) of the 100 Table 7 photos for which the source gave an answer = 55. |
| L335.2 | R | 1.39 |  | Painted ruler, final version: the spread of its size errors divided by the spread of the size errors e of the four-model average (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L; equal weights on log depth; cam… |
| L335.3 | R | .63 |  | Painted ruler, final version: correlation between its size errors and the size errors e of the four-model average across the answered photos of the 100 = .63. The limit is .3, and this value breaks it. |
| L336.1 | R | 98 |  | Language model Molmo3-4B judging which of two photos shows the farther scene: share (%) of the 100 Table 7 photos answered = 98. |
| L336.2 | R | 3.34 |  | Molmo3-4B two-photo comparison: the spread of its implied size errors divided by the spread of the four-model average's size errors on the same photos = 3.34 (limit 1.5, broken). |
| L336.3 | R | .19 |  | Molmo3-4B two-photo comparison: correlation of its implied errors with the four-model average's size errors = .19 (limit .3). |
| L337.1 | R | 100 |  | Second language model Qwen3.5-9B, same two-photo question: share (%) of the 100 Table 7 photos answered = 100. |
| L337.2 | R | 3.85 |  | Qwen3.5-9B two-photo comparison: the spread ratio against the four-model average's size errors = 3.85 (limit 1.5, broken). |
| L337.3 | R | .19 |  | Qwen3.5-9B two-photo comparison: correlation with the four-model average's size errors = .19 (limit .3). |
| L338.1 | R | 32 |  | Real objects in the photo with sizes from a language model (final, repaired version): share (%) of the 100 Table 7 photos answered = 32. The limit for this source is 30%. |
| L338.2 | R | 1.82 |  | Real-objects source, final version: the spread ratio of its size errors to those of the four-model average on the answered photos = 1.82 (limit 1.5, broken). |
| L338.3 | R | .79 |  | Real-objects source, final version: correlation of its size errors with the four-model average's size errors = .79 (limit .3, broken). |
| L341.1 | R | 1.76 |  | Painted ruler, FIRST (pre-repair) version: the spread ratio against the four-model average's size errors on the Table 7 photos = 1.76. |
| L341.2 | R | .23 |  | Painted ruler, first version: correlation with the four-model average's size errors = .23. |
| L341.3 | R | 2.87 |  | Real-objects source, first (pre-repair) version: spread ratio = 2.87. |
| L341.4 | R | .56 |  | Real-objects source, first version: correlation with the four-model average's size errors = .56. |
| L343.w1 | R | 3 | L318.w1 | Number of the three second-opinion sources that failed their limits = all three. |
| L359.1 | C | 81 |  | Number of photos from locked ETH3D scenes included in an average that was seen once = 81. The average was over all 454 ETH3D photos of five models' published results (S4). |
| L359.w1 | C | 1 |  | Number of cases in which an average holding all 81 locked ETH3D photos was seen = one. |
| L359.w2 | C | 0 |  | Number of locked ETH3D photos opened for this paper, as far as the records show = none (0). |
| L359.w3 | C | 1 |  | Number of programs committed only after their score = one (S4: the program that first compared the 18 published runs with one constant). |
| L505.2 | C | 81 | L359.1 | How many of those 454 ETH3D photos come from the ETH3D scenes locked for later use. Count of photos. |
| L510.1 | C | 16 | L321.1 | Number of further ideas in the Table 6 row '16 further ideas and a second look at older ones, on stored predictions'. Count of ideas. |
| L528.2 | C | 146 |  | Number of training runs of one small image classifier trained in groups of its parts. Count of runs. |
| L528.3 | C | 46 |  | Number of grouped training runs whose groups were neurons that influence each other. Count. |
| L528.4 | C | 50 |  | Number of grouped training runs with groups of random neurons. Count. |
| L528.5 | C | 50 |  | Number of grouped training runs with whole layers as groups. Count. |
| L528.7 | R | 14 |  | Number of the 50 ordinary-training runs of the small image classifier, with a smaller budget, whose accuracy was within .3 points of ordinary training. Count of runs. |
| L528.8 | C | 50 |  | Number of ordinary-training runs with a smaller budget. Count. |
| L528.w1 | R | 0 |  | Number of the 146 grouped-training runs of the small image classifier (46 with interacting-neuron groups, 50 with random-neuron groups, 50 with whole-layer groups) whose accuracy was within .3 points of ordinary training… |

### G14b_misc (41 rows)

| id | kind | printed | dup of | description |
|---|---|---|---|---|
| L75.2 | A | 10 |  | Relative depth deviation implied by e = -0.10. Compute exp(-0.10) - 1 and express it in %. The paper prints this as 'about 10% too near' (negative e = predicted depth nearer than the truth). |
| L97.1 | C | ~5 |  | Share (%) of photo sizes (input width x height) for which the public UniDepthV2 code returned a depth map one pixel wide. This is the fault that we repaired. |
| L97.w1 | C | 0 |  | Number of photos, in our own UniDepthV2 runs, whose size triggers the one-pixel-wide fault. Photos counted: the seven benchmarks and the three sets of Table 1 (ZEDD, RELLIS-3D, FIORD). |
| L111.1 | A | 0 |  | Input of a worked value of the cut formula: c = 0. |
| L111.2 | A | 29 |  | cut = 1 - sqrt((1 + c)/2) at c = 0, in %, rounded to an integer. |
| L111.3 | A | .15 |  | Input of a worked value of the cut formula: c = .15. |
| L111.4 | A | 24 |  | cut = 1 - sqrt((1 + c)/2) at c = .15, in %, rounded to an integer. |
| L111.5 | A | .50 |  | Input of a worked value of the cut formula: c = .50. |
| L111.6 | A | 13 |  | cut = 1 - sqrt((1 + c)/2) at c = .50, in %, rounded to an integer. |
| L113.7 | A | .0123 |  | mean(a*b) over the three example places, with a = (.10, -.05, .20) and b = (.08, .02, .15), rounded to 4 decimals. |
| L113.8 | A | .0175 |  | mean(a^2) over the three example places, a = (.10, -.05, .20). |
| L113.9 | A | .0098 |  | mean(b^2) over the three example places, b = (.08, .02, .15), rounded to 4 decimals. |
| L113.10 | A | .90 |  | c = 2*mean(ab) / (mean(a^2) + mean(b^2)) for the example, rounded to 2 decimals. |
| L113.11 | A | 2.4 |  | cut = 1 - sqrt((1 + c)/2) for the example, in %, one decimal. Equivalently, 1 - RMSE of the average (a+b)/2 divided by R. |
| L113.12 | A | .117 |  | Pooled error of the example: R = sqrt((mean(a^2) + mean(b^2))/2), three decimals (the 'from' value of the cut). |
| L113.13 | A | .114 |  | Root mean square, over the three example places, of the average (a+b)/2; equals R*sqrt((1+c)/2). Three decimals (the 'to' value of the cut). |
| L113.14 | A | .099 |  | Root mean square error of line b alone in the example: sqrt(mean(b^2)), three decimals. |
| L113.15 | A | 15 |  | How much worse the average is than the better line (b) in the example: (RMS of (a+b)/2) / (RMS of b) - 1, in %, rounded to an integer. |
| L141.1 | C | 4,325 |  | Total number of photos of the seven benchmarks (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER) in the MoGe benchmark package that have per-photo results published with [1]. |
| L354.2 | C | 32 |  | Number of exposed photos in the settings comparison = 32. These are Argoverse 2 photos according to section 4.2 ('for Argoverse 2, behind the note on settings in section 6'). |
| L354.3 | R | .086 |  | UniK3D: at input width 380 px, on 32 exposed (Argoverse 2) photos, the mean over photos of the difference in predicted ln depth between our settings (highest resolution level) and the makers' default settings = .086. Pos… |
| L354.4 | R | .035 |  | UniDepthV2: the same mean ln-depth difference (defaults nearer than ours) at width 380 px on the 32 photos = .035. |
| L354.6 | R | ≤ .012 |  | At width 816 px, the largest absolute mean ln-depth difference between default and our settings over the two models (UniK3D, UniDepthV2), on the 32 photos = at most .012. |
| L354.w1 | R | 0 |  | At width 1516 px, the mean ln-depth differences between default and our settings for UniK3D and UniDepthV2 on the 32 photos = 0 ('not at all'). |
| L354.w2 | C | 6 |  | Number of benchmarks (of the seven) behind the 179 photos = six (all but DIODE). |
| L357.1 | C | 120 |  | Number of photos used in the second run of two trained-network runs = 120. |
| L357.w1 | C | 2 |  | Number of the trained size network's three runs (random starts) that were run a second time = two. |
| L457.1 | R | .63 [.25, .97] |  | Share of the size error of the fixed average of four models (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L) that a small network reproduces, inside data sets (each set's mean removed), unknown camera, with a … |
| L457.4 | C | 78 |  | Lower end of the simulated coverage: the share (%) of made-up (simulated) worlds in which the 95% interval of the L457.1 statistic contained the true value. |
| L457.5 | C | 90 |  | Upper end of the simulated coverage (%) of the 95% interval of the L457.1 statistic in made-up worlds. |
| L457.w1 | C | 4 |  | Number of such small networks (other image encoder, sources not listed by the four models) that were built. The reported one is one of them. |
| L457.w2 | C | 2 |  | Both (2 of 2) training sources of this network had passed a data filter built with MoGe-2. |
| L465.1 | C | 654 |  | Number of NYUv2 photos in the benchmark (per-photo results) used for the bound. |
| L465.2 | R | .067 |  | Square root of an upper bound on what a photo lacks: the mean, over the 654 NYUv2 photos (each photo counted equally), of (a_i − ā)(b_i − b̄). Here a_i is the MoGe line's size error (mean e of MoGe-2 and MetricAnything) … |
| L465.3 | R | .056 |  | As L465.2 (root of the mean product of the centred per-photo errors of the MoGe and Uni lines, 654 NYUv2 photos), with the true camera. ln units. |
| L465.4 | A | 7 |  | Conversion of .067 ln units to a size share: exp(.067) − 1 = 6.9%, about 7%. |
| L465.5 | A | 6 |  | Conversion of .056 ln units to a size share: exp(.056) − 1 = 5.8%, about 6%. |
| L524.3 | R | ~71 |  | Lower end of the range: number of separate places needed to detect a 5% gain (in mean /e/ against a named model) in about 80% of tests, assuming results vary moderately between places. [P] |
| L524.4 | R | 502 |  | Upper end of the range: number of separate places needed to detect a 5% gain in about 80% of tests, under moderate between-place variation (an assumption). [P] |
| L524.5 | R | 300 |  | Lower end of the range: number of separate places needed to detect a 5% gain in about 80% of tests. Uses the between-place spread measured on the photos of Table 1 (ZEDD, RELLIS-3D, FIORD: 338 photos, 70 places; unknown … |
| L524.6 | R | 2,983 |  | Upper end of the range: number of separate places needed to detect a 5% gain in about 80% of tests, using the spread measured on the Table 1 photos between the average of four and MetricAnything or UniK3D-L (the other of… |
