# D11_new: frozen list of the numbers new in paper draft 11 (0c1aa34), for blind replication

Frozen before any recomputation. The numbers are those of draft 11 (commit 0c1aa34, sha256 of the paper 7ab5e7de…5261) that no frozen A1 row covers after binding (I2_twin). Tolerances, kinds, blindness and the positive control are those of A1 (`../LIST.md`), with one more kind: X = Table 2 or section 5.2, closed data (D131), not recomputed. Row ids are M<line>.<k> (draft-11 line numbers).

1058 rows: R 362, C 184, A 12, M 237, L 59, T 197, X 7. In scope: 558. Extracted numbers without a classifier row: 0.

| Group | Rows | What |
|---|---:|---|
| N1_front_methods | 77 | Abstract, introduction, related work, sections 3 and 4, conclusion |
| N2_51_53_S1_S2 | 61 | Sections 5.1 to 5.3 and S1, S2 (5.2 is closed: kind X) |
| N3_54_56_S3_S5_6 | 131 | Sections 5.4 to 5.6, 6, S3, S4, S5 |
| N4_S6_S7 | 49 | S6 the camera of DIODE, S7 the measured depth on the photos |
| N5_S8 | 62 | S8 how the photos were cut |
| N6_S9_text | 65 | S9 text around Table S8 |
| N7_tableS8_a | 63 | Table S8, first half of the rows |
| N8_tableS8_b | 50 | Table S8, second half of the rows and its notes |

## Rows

| id | kind | group | printed | dup of | description |
|---|---|---|---|---|---|
| M16.3 | T |  | 0 |  | h an interval above 0. Two still do if MoGe-2 gets one constant fitted elsewhere, none when both get |
| M16.5 | R | N1_front_methods | 4 |  | Number of the 7 benchmarks on which adding one constant (a log-depth shift fitted on the other benchmarks) to MoGe-2 lowers its mean /e/ (size error). Unknown camera, photos cut by the loader, places  |
| M16.6 | T |  | 7 |  | n camera (on 4 of 7 sets) and raises it by 15.3% [11.7, 19.7] with the true one (on all 7). As far a |
| M16.8 | R | N1_front_methods | 7 |  | Number of the 7 benchmarks on which the fitted constant raises MoGe-2's mean /e/ when MoGe-2 is given the true camera ('on all 7'). Constant fitted on the other benchmarks, cut photos. |
| M16.12 | R | N1_front_methods | .54 [.29, .79] |  | Place part c_place between the MoGe line (MoGe-2, MetricAnything: mean of members' signed e) and the Uni line (UniDepthV2-L, UniK3D-L), unknown camera, cut photos. c_place = 2 mean(ab)/(mean(a^2)+mean |
| M16.13 | T |  | 1 |  | r the benchmarks (1 = full agreement; uncropped .50); a new one may show none. [E] We take the measu |
| M16.14 | R | N1_front_methods | .50 |  | Same pooled place part (MoGe line vs Uni line, unknown camera, mean over the seven benchmarks) on whole, uncut photos: .50. |
| M16.w1 | R | N1_front_methods | 0 |  | Number of the 18 published runs that still have less size error than MoGe-2 with an interval above 0 when both get the true camera: none. Seven benchmarks, gain in mean /e/, sets equal, intervals over |
| M16.w2 | R | N1_front_methods | 0 |  | Number of leads over MoGe-2 (gain in mean /e/ among the 18 published runs) that hold when the seven benchmarks are the sample (t interval over the seven per-set values, 6 degrees of freedom, above 0): |
| M16.w3 | C | N1_front_methods | 3 |  | Number of photo sets new to the project used in the fixed-rule test (ZEDD, RELLIS-3D, FIORD), 338 photos. |
| M16.w4 | M |  | 4 |  | Number of models in the fixed average tested on the new sets. |
| M16.w5 | C | N1_front_methods | 5 |  | Number of models run on the three new sets, the best of which the average is compared with. |
| M16.w6 | R | N1_front_methods | 7 |  | Number of the ten sets of Table 4 on which the later check against the photos (planted-fault check) could not decide whether the measured depth is right. |
| M16.w7 | C | N1_front_methods | 0 |  | Number of the ten sets on which the check against the photos can see a wrong distance: none (by design of the check). |
| M24.1 | T |  | 1 |  | ## 1. Introduction |
| M26.1 | L |  | 12 |  | r. In a study of 12 models on seven benchmarks, 79.3% of the failures it examined, pooled over 20 ru |
| M26.2 | L |  | 79.3 |  | en benchmarks, 79.3% of the failures it examined, pooled over 20 runs, 12 with and 8 without the tru |
| M26.3 | L |  | 20 |  | ned, pooled over 20 runs, 12 with and 8 without the true camera, were of this kind [1]; without DIOD |
| M26.4 | L |  | 12 |  | led over 20 runs, 12 with and 8 without the true camera, were of this kind [1]; without DIODE, a set |
| M26.5 | L |  | 8 |  | runs, 12 with and 8 without the true camera, were of this kind [1]; without DIODE, a set whose camer |
| M26.6 | C | N1_front_methods | 80.3 |  | Share of the examined failures that are of the size kind (one factor per photo brings at least 90% of pixels within 1.25), pooled over the 20 runs of [1] as for 79.3%, leaving DIODE out; recounted by  |
| M26.7 | M |  | 1.25 |  | in a factor of 1.25 of the truth. It is of this kind if one factor for the whole photo brings at lea |
| M26.8 | M |  | 90 |  | of this kind if one factor for the whole photo brings at least 90% of its pixels within that range.) |
| M38.1 | T |  | 1 |  | 1. Two controls for a claimed gain in size: the older model plus one constant tha |
| M38.3 | T |  | 0 |  | an interval above 0 with unknown camera; two, the largest Depth Pro 2 and MetricAnything, still do b |
| M38.4 | T |  | 2 |  | 5.5). Our own average of contribution 2 stays ahead of MetricAnything beside both (section 5.1). [P] |
| M38.w1 | R | N1_front_methods | 5 |  | Number of the 18 published runs of [1] with less size error (mean /e/) than MoGe-2 with a 95% interval over places above 0; seven benchmarks, unknown camera, sets equal. |
| M38.w2 | R | N1_front_methods | 2 |  | Number of those runs (the largest Depth Pro 2 and MetricAnything) still ahead with an interval above 0 of MoGe-2 plus one constant fitted elsewhere, unknown camera, seven benchmarks; also when every m |
| M38.w3 | R | N1_front_methods | 0 | M16.w2 | With the seven benchmarks as the sample (t interval over seven per-set values), number of the leads in the three counts (over MoGe-2, over MoGe-2 plus constant, true camera) that hold: none. |
| M38.w4 | R | N1_front_methods | 3 |  | Number of the three counts (ahead of MoGe-2; ahead of MoGe-2 plus constant; ahead with true camera) that change when a certain single benchmark is left out: each of the three. |
| M38.w5 | C | N1_front_methods | 8 |  | Number of models tried as the 'older model' when asking whether the fitted constant matters as a control (S9). |
| M39.1 | T |  | 2 |  | 2. A check on data that were new to us: with unknown camera, on photos cut with t |
| M39.3 | T |  | 0 |  | he interval above 0 hangs on RELLIS-3D, five drives on one campus (without it 14.8% [−.7, 29.3]). [F |
| M39.4 | R | N1_front_methods | 14.8 [−.7, 29.3] |  | Gain (% cut in mean /e/) of the plain log-depth average of four public models over the model named in advance, leaving RELLIS-3D out (ZEDD and FIORD only), unknown camera, photos cut with the true cam |
| M39.w1 | M |  | 4 | M16.w4 | Number of public models in the plain average. |
| M39.w2 | C | N1_front_methods | 5 | M79.10 | Number of drives (on one campus) that make up RELLIS-3D. |
| M39.w3 | C | N1_front_methods | 5 | M16.w5 | Number of models run on the new sets ('best of the five'). |
| M40.1 | T |  | 3 |  | 3. For two lines of models, how far their size errors agree from place to place: |
| M40.2 | R | N1_front_methods | .54 [.29, .79] | M16.12 | Pooled place part over the seven benchmarks, MoGe line vs Uni line, unknown camera, cut photos, with t interval: .54 [.29, .79]. |
| M40.3 | T |  | 1 |  |  seven benchmarks (1 = full agreement), and all seven are positive. We counted this average after we |
| M40.4 | R | N1_front_methods |  [−.31, .93] |  | Range in which the place part of one further benchmark could lie (prediction interval from the seven per-benchmark c_place values, MoGe vs Uni line, unknown camera, cut photos): [−.31, .93]. |
| M40.w1 | R | N1_front_methods | 7 |  | Number of the seven benchmarks with a positive place part (point value), unknown camera, cut photos: all seven. |
| M42.1 | T |  | 4 |  | 4. An observation on the published laser points of two data sets, made by our AI |
| M42.w1 | C | N1_front_methods | 2 |  | Number of data sets whose published laser points the observation concerns. |
| M42.w2 | C | N1_front_methods | 0 |  | Number of persons who checked the observation, as far as the records show: none. |
| M48.w1 | C | N1_front_methods | 1 |  | Number of rounds in which the 51 ideas were written down, with reject rules written before the tests. |
| M48.w2 | C | N1_front_methods | 0 |  | Number of the 33 cheaply tested ideas of the first round that led to a method: none. |
| M48.w3 | C | N1_front_methods | 1 |  | Number of the 23 later-search tests whose rules were not fixed first (the comparison with the true camera of section 5.5); the other 22 had them fixed first. |
| M48.w4 | C | N1_front_methods | 0 |  | Number of the later-search tests that led to a method: none. |
| M53.1 | T |  | 2 |  | ## 2. Related work |
| M55.1 | L |  | 6 |  |  camera, at least 6 of their 12 models fail on 7.8% of the photos (data sets counted equally); witho |
| M55.2 | L |  | 12 |  | least 6 of their 12 models fail on 7.8% of the photos (data sets counted equally); without DIODE (se |
| M55.3 | L |  | 7.8 |  |  models fail on 7.8% of the photos (data sets counted equally); without DIODE (section 6) we count 5 |
| M55.4 | C | N1_front_methods | 5.3 |  | Share of photos on which at least 6 of the 12 models of [1] fail with known camera, data sets counted equally, leaving DIODE out; computed by the project from Table 5 of [1]: 5.3%. |
| M55.5 | L |  | 6.4 |  |  still hold for 6.4%. Of the 408 photos behind the 7.8%, 394 come from HAMMER and DIODE, where 99.5% |
| M55.6 | L |  | 408 |  | or 6.4%. Of the 408 photos behind the 7.8%, 394 come from HAMMER and DIODE, where 99.5% and 82% of t |
| M55.7 | L |  | 7.8 | M55.3 | hotos behind the 7.8%, 394 come from HAMMER and DIODE, where 99.5% and 82% of the failing models err |
| M55.8 | L |  | 394 |  | ehind the 7.8%, 394 come from HAMMER and DIODE, where 99.5% and 82% of the failing models err in the |
| M55.9 | L |  | 99.5 |  | d DIODE, where 99.5% and 82% of the failing models err in the same direction. Without the camera, th |
| M55.10 | L |  | 82 |  |  where 99.5% and 82% of the failing models err in the same direction. Without the camera, three of t |
| M55.11 | L |  | 84 |  |  laboratory sequences the sequence explains 84% of the variation in signed size error, the model 7%. |
| M55.12 | L |  | 7 |  |  laboratory sequences the sequence explains 84% of the variation in signed size error, the model 7%. |
| M55.13 | L |  | 5.1 |  | not in every measure (the largest Depth Pro 2 [27] fails on 5.1% of the photos, MoGe-2 on about 8%). |
| M55.14 | L |  | 8 |  | not in every measure (the largest Depth Pro 2 [27] fails on 5.1% of the photos, MoGe-2 on about 8%). |
| M55.w1 | L |  | 6 |  |  |
| M55.w2 | L |  | 3 |  |  |
| M55.w3 | L |  | 4 |  |  |
| M55.w4 | L |  | 8 |  |  |
| M57.1 | L |  | 20 |  | ne removed about 20% of the error.        Kubota and Fukiage [23] compared the depth errors of 69 mo |
| M57.2 | L |  | 69 |  | e depth errors of 69 models after aligning scale and shift: models group partly by training set, and |
| M57.3 | L |  | 17 |  | o err alike [25], 17 vision-language models vote like about three [4], and many climate models count |
| M57.4 | L |  | .77 |  | l had errors correlated at .77 or more, but one that reads the video directly only at .3 to .54 [3]. |
| M57.5 | L |  | .3 |  | directly only at .3 to .54 [3].              That averages keep a shared error is well known [2, 5]. |
| M57.6 | L |  | .54 |  | directly only at .3 to .54 [3].              That averages keep a shared error is well known [2, 5]. |
| M57.w1 | L |  | 3 |  |  |
| M59.w1 | M |  | 0.5 |  |  |
| M59.w2 | M |  | 0.333 |  |  |
| M63.1 | L |  | .38 |  | o [35] has from .38 (unknown camera) to .89 (true camera) of its pixels within a factor of 1.25. MoG |
| M63.2 | L |  | .89 |  | nown camera) to .89 (true camera) of its pixels within a factor of 1.25. MoGe-2, FoundationGeo, Metr |
| M63.3 | M |  | 1.25 | M26.7 | hin a factor of 1.25. MoGe-2, FoundationGeo, MetricAnything and [1] share a loader or numbers and co |
| M63.w1 | C | N1_front_methods | 1 |  | Number of independent evaluations that MoGe-2, FoundationGeo, MetricAnything and [1] count as, since they share a loader or numbers. |
| M63.w2 | C | N1_front_methods | 0 |  | Number of other published evaluations found in the project's survey that cut test photos with the true camera: none. |
| M63.w3 | C | N1_front_methods | 0 |  | Number of tables found in the survey that change only the cut: none. |
| M65.1 | T |  | 2307.15061 |  | 23, arXiv 2307.15061.)        For models without metric size, one constant is a known control: one s |
| M65.w1 | C | N1_front_methods | 0 |  | Number of works found in a limited search that average several metric depth models and measure the shared size error: none. |
| M65.w2 | L |  | 6 |  |  |
| M65.w3 | L |  | 0.167 |  |  |
| M69.1 | T |  | 3 |  | ## 3. Measuring size error |
| M71.1 | T |  | 3.1 |  | ### 3.1 The error of one photo |
| M77.1 | T |  | −.10 |  | s its sign: e = −.10 means that the scene comes out about 10% too near. No prediction is rescaled to |
| M77.3 | M |  | 1,321 |  | w strongly the lens magnifies. On DIODE we used 1,321 pixels, not the value in the camera file (S6). |
| M77.w1 | T |  | 10 |  |  |
| M79.1 | C | N1_front_methods | 157 |  | Number of places (blocks of 8 consecutive photo numbers) on NYUv2: 157. |
| M79.2 | M |  | 8 |  |  are 157 blocks of 8 photo numbers; the photos come from 215 rooms. On DDAD they are 50 blocks of 80 |
| M79.3 | C | N1_front_methods | 215 |  | Number of rooms from which the NYUv2 benchmark photos come: 215. |
| M79.4 | C | N1_front_methods | 50 |  | Number of places (blocks of 80 frame numbers) on DDAD: 50. |
| M79.5 | M |  | 80 |  |  are 50 blocks of 80 frame numbers; 37 of them mix two or three scenes, and by their start times the |
| M79.6 | C | N1_front_methods | 37 |  | Number of the 50 DDAD blocks that mix two or three scenes: 37. |
| M79.7 | C | N1_front_methods | 50 |  | Number of DDAD scenes (stated as 50 scenes). |
| M79.8 | C | N1_front_methods | 23 |  | Number of drives behind the 50 DDAD scenes, judged by start times (scenes at most 60 seconds apart count as one drive): 23. |
| M79.9 | C | N1_front_methods | 20 |  | Number of places (time blocks) on RELLIS-3D: 20. |
| M79.10 | C | N1_front_methods | 5 |  | Number of drives from which the RELLIS-3D blocks come: 5. |
| M79.13 | C | N1_front_methods | 7 |  | Number of scenes in HAMMER (its places): 7. |
| M79.w1 | C | N1_front_methods | 3 |  | Maximum number of scenes mixed in one of the mixed DDAD blocks ('two or three': 2 to 3). |
| M83.1 | M |  | 95 |  | in brackets) are 95% intervals. The usual kind is *over places*: we redraw whole places, mostly 10,0 |
| M83.2 | M |  | 10,000 |  | aces, mostly 10,000 times, and take the middle 95% ("exact": all possible draws). The data sets stay |
| M83.3 | M |  | 95 | M83.1 | d take the middle 95% ("exact": all possible draws). The data sets stay fixed, so it says what holds |
| M83.4 | M |  | 6 |  | en values (6 degrees of freedom), given for the main results (sections 5.3 and 5.5). For a gain, its |
| M83.w1 | M |  | 7 |  |  |
| M85.1 | T |  | 0 |  | nterval leaves out 0; "not shown" never means "equal". A verdict is **on the edge** if fewer than 19 |
| M85.2 | M |  | 19 |  | ** if fewer than 19 of 20 random starts of the draws give it; we set this rule late, before we count |
| M85.3 | M |  | 20 |  |  fewer than 19 of 20 random starts of the draws give it; we set this rule late, before we counted by |
| M87.1 | T |  | 3.2 |  | ### 3.2 Models and lines |
| M89.w1 | M |  | 5 |  |  |
| M99.7 | T |  | 0, |  | t .43). The interval of each difference includes 0, also without DIODE, so this settles nothing. [E] |
| M99.w1 | C | N1_front_methods | 4 |  | Number of further models added in the encoder-family comparison with the true camera (S8). |
| M99.w2 | C | N1_front_methods | 6 |  | Number of runs of those four further models. |
| M101.1 | T |  | 2, |  | coders, and DINOv2, the start of MoGe-2, learned from web photos picked in part for their likeness t |
| M101.w1 | C | N1_front_methods | 4 |  | Number of models of the two lines, all of which start from DINO image encoders. |
| M101.w2 | L |  | 8 |  |  |
| M101.w3 | A | N1_front_methods | 5 |  | Real training sets of MoGe-2 not named in the sentence: 8 total minus the 3 named (A2D2, Argoverse 2, ARKitScenes) = 5. |
| M103.1 | M |  | 3,600 |  | at it allows: 3,600 for MoGe-2 and MetricAnything, 2,500 for FoundationGeo-1.1, about 2,900 to 3,100 |
| M103.2 | M |  | 2,500 |  | tricAnything, 2,500 for FoundationGeo-1.1, about 2,900 to 3,100 for the Uni models. With these setti |
| M103.3 | M |  | 2,900 |  | eo-1.1, about 2,900 to 3,100 for the Uni models. With these settings they give back the published er |
| M103.4 | M |  | 3,100 |  | bout 2,900 to 3,100 for the Uni models. With these settings they give back the published errors of t |
| M103.5 | C | N1_front_methods | 640 |  | Smallest photo width in pixels among the seven benchmarks' photos: 640. |
| M103.6 | C | N1_front_methods | 2,048 |  | Largest photo width in pixels among the seven benchmarks' photos: 2,048. |
| M103.7 | R | N1_front_methods | .0006 |  | Agreement of the project's runs with the published errors on the seven benchmarks under these settings: the 'middle' (median) absolute difference, .0006 at most (presumably the maximum over the five m |
| M103.8 | M |  | 1,200 |  | nd with about 1,200 tokens some verdicts change (section 5.5). A fault that we repaired in the publi |
| M105.w1 | T |  | 10 |  |  |
| M105.w2 | C | N1_front_methods | 10 |  | Number of ETH3D scenes for which the loader step was left out (sections 5.6 and S2). |
| M107.1 | T |  | 3.3 |  | ### 3.3 How much two lines share |
| M111.1 | T |  | 2 |  | > c = 2 · mean(a·b) / ( mean(a²) + mean(b²) ), |
| M113.1 | T |  | 1 |  | over places. c is 1 only when the errors are equal, and 0 when they are unrelated and at least one l |
| M113.2 | T |  | 0 |  | rs are equal, and 0 when they are unrelated and at least one line is right on average. A common offs |
| M113.3 | T |  | 0, |  | an push it below 0, and lines of unequal accuracy cannot reach 1. Let R = √((mean(a²) + mean(b²))/2) |
| M113.4 | T |  | 1 |  | uracy cannot reach 1. Let R = √((mean(a²) + mean(b²))/2) be the **pooled error** of the two lines. T |
| M113.5 | T |  | 2 |  | ean(a²) + mean(b²))/2) be the **pooled error** of the two lines. The root mean square error of their |
| M115.1 | T |  | 1 |  | > cut = 1 − √( (1 + c) / 2 ). |
| M115.2 | T |  | 1 |  | > cut = 1 − √( (1 + c) / 2 ). |
| M115.3 | T |  | 2 |  | > cut = 1 − √( (1 + c) / 2 ). |
| M119.1 | M |  | .10 |  | places have a = (.10, −.05, .20) and b = (.08, .02, .15). Then mean(ab) = .0123, mean(a²) = .0175 an |
| M119.2 | M |  | −.05 |  |  have a = (.10, −.05, .20) and b = (.08, .02, .15). Then mean(ab) = .0123, mean(a²) = .0175 and mean |
| M119.3 | M |  | .20 |  | e a = (.10, −.05, .20) and b = (.08, .02, .15). Then mean(ab) = .0123, mean(a²) = .0175 and mean(b²) |
| M119.4 | M |  | .08 |  | 05, .20) and b = (.08, .02, .15). Then mean(ab) = .0123, mean(a²) = .0175 and mean(b²) = .0098, so c |
| M119.5 | M |  | .02 |  | 0) and b = (.08, .02, .15). Then mean(ab) = .0123, mean(a²) = .0175 and mean(b²) = .0098, so c = .90 |
| M119.6 | M |  | .15 |  | nd b = (.08, .02, .15). Then mean(ab) = .0123, mean(a²) = .0175 and mean(b²) = .0098, so c = .90 and |
| M119.w1 | M |  | 3 |  |  |
| M123.1 | T |  | 3.4 |  | ### 3.4 The ruler has errors too |
| M127.1 | T |  | 1 |  | > c = 1 − mean(D²) / (2V). |
| M127.2 | T |  | 2 |  | > c = 1 − mean(D²) / (2V). |
| M135.1 | T |  | 4 |  | ## 4. Data, and the test we planned |
| M137.1 | T |  | 4.1 |  | ### 4.1 The test we planned |
| M139.3 | M |  | 65 |  | hotos were to be cut to a width of 65 degrees with their true camera, which the models are not told. |
| M139.w1 | C | N1_front_methods | 0 |  | Number of the model papers that could be read (stored texts of the five models' papers [10] to [14]) that name Wanderland or MAN TruckScenes (text search). |
| M141.1 | M |  | 95 |  | on both, a lower 95% bound of at least .15 for the rank correlation and, after correction for errors |
| M141.2 | M |  | .15 |  | und of at least .15 for the rank correlation and, after correction for errors of the measured depth, |
| M141.3 | M |  | .25 |  | place fell below .25, and as not shown otherwise. All errors of the measured depth together were all |
| M141.4 | M |  | .025 |  | 5, and as not shown otherwise. All errors of the measured depth together were allowed to reach .025. |
| M145.1 | T |  | 4.2 |  | ### 4.2 Photos used before |
| M147.2 | T |  | 4.0 |  |  with [1] (CC BY 4.0, version 4e0fb8cb), checked against the public files, and our own runs where we |
| M147.3 | T |  | 4 |  | CC BY 4.0, version 4e0fb8cb), checked against the public files, and our own runs where we say so. ET |
| M147.4 | T |  | 0 |  |  BY 4.0, version 4e0fb8cb), checked against the public files, and our own runs where we say so. ETH3 |
| M147.5 | T |  | 8 |  |  4.0, version 4e0fb8cb), checked against the public files, and our own runs where we say so. ETH3D e |
| M147.6 | C | N1_front_methods | 10 |  | Number of ETH3D scenes that enter the seven-benchmark analysis (those not locked for later use). |
| M147.7 | C | N1_front_methods | 13 |  | Total number of ETH3D scenes in the benchmark as packaged. |
| M147.8 | C | N1_front_methods | 373 |  | Number of ETH3D photos in the 10 scenes that enter. |
| M147.9 | C | N1_front_methods | 454 |  | Total number of ETH3D photos over all 13 scenes. |
| M147.10 | T |  | 515 |  | m the colour camera of the L515 depth sensor, not from the polarisation camera that its papers name. |
| M147.w1 | C | N1_front_methods | 7 |  | Number of public benchmarks used (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER). |
| M147.w2 | C | N1_front_methods | 3 |  | Number of ETH3D scenes locked for later use and left out. |
| M147.w3 | C | N1_front_methods | 1 |  | Number of DDAD photos that appear twice in the evaluated set, each time with a different depth file. |
| M147.w4 | C | N1_front_methods | 2 |  | Number of distinct depth files attached to the doubled DDAD photo. |
| M148.5 | C | N1_front_methods | 5 |  | Number of distinct drives behind the 20 RELLIS-3D time blocks. |
| M148.w1 | C | N1_front_methods | 3 |  | Number of later data sets (ZEDD, RELLIS-3D, FIORD). |
| M148.w2 | C | N1_front_methods | 1 |  | Number of campuses on which the 5 RELLIS-3D drives lie. |
| M149.w1 | C | N1_front_methods | 2 |  | Number of further data sets (ARKitScenes video, Argoverse 2) used to train/check the size network and fit the constant. |
| M149.w2 | C | N1_front_methods | 5 |  | Number of the models of section 3.2 that list both ARKitScenes and Argoverse 2 as training data (all five). |
| M150.w1 | C | N1_front_methods | 1 |  | Number of additional check-only data sets (TUM-Ref). |
| M154.1 | T |  | 5 |  | ## 5. Results |
| M156.1 | T |  | 5.1 |  | ### 5.1 An average of four models on photos new to us |
| M158.w1 | M |  | 6 |  |  |
| M158.w2 | M |  | 8 |  |  |
| M158.w3 | R | N2_51_53_S1_S2 | 6 |  | Number of the seven benchmarks on which the leave-one-set-out choice (model with smallest size error, mean /e/, on the other six, from the fixed list of eight, unknown camera) is MetricAnything; the s |
| M158.w4 | M |  | 5 |  |  |
| M160.w1 | M |  | 4 |  |  |
| M160.w2 | C | N2_51_53_S1_S2 | 3 | M148.w1 | Number of data sets new to the authors on which the fixed average was scored once. |
| M173.1 | M |  | 8 |  | e rule asked for at least 8%, an interval above 0 and no set more than 5% worse, and it was met. [F] |
| M173.2 | T |  | 0 |  | an interval above 0 and no set more than 5% worse, and it was met. [F]        In side analyses fixed |
| M173.3 | M |  | 5 |  |  no set more than 5% worse, and it was met. [F]        In side analyses fixed in advance, the gain r |
| M175.5 | R | N2_51_53_S1_S2 | 11.5 [4.7, 17.5] |  | Gain (cut in mean /e/, %; positive = average better) of the signed-error average of MetricAnything, FoundationGeo-1.1, UniDepthV2-L and UniK3D-L over MetricAnything on the seven benchmarks, unknown ca |
| M175.6 | R | N2_51_53_S1_S2 | 11.2 [3.9, 17.5] |  | Same gain as M175.5 (four-model signed-error average over MetricAnything, seven benchmarks, unknown camera, sets equal) on whole (uncut) photos; interval [3.9, 17.5] over places. |
| M175.8 | R | N2_51_53_S1_S2 | 29.4 |  | Gain (%, cut in mean /e/) of the same four-model signed-error average over MetricAnything on TUM-Ref (one office, 215 photos), unknown camera, whole photos. |
| M175.w1 | C | N2_51_53_S1_S2 | 1 |  | Number of rooms/offices in TUM-Ref. |
| M177.w1 | M |  | 1 |  |  |
| M177.w2 | C | N2_51_53_S1_S2 | 5 |  | Number of single models run on the ZEDD, RELLIS-3D and FIORD photos (the four members and MoGe-2), among which UniK3D-L has the smallest size error. |
| M179.5 | R | N2_51_53_S1_S2 |  [1.8, 52.3] |  | 95% interval, redrawing whole drives (5) on RELLIS-3D, for the excess size error (mean /e/, %; positive = average worse) of the four-model average of Table 1 over its member UniK3D-L, unknown camera,  |
| M179.7 | T |  | 0 |  |  1 over all three sets keeps an interval above 0 if whole drives are redrawn: 16.5% [4.2, 28.4]. [P] |
| M182.1 | X |  | 5.2 |  | ### 5.2 The test we did not run |
| M186.w1 | X |  | 0 |  |  |
| M191.w1 | X |  | 2 |  |  |
| M193.w1 | X |  | 2 |  |  |
| M195.1 | X |  | 10 |  | that scatters by 10% inside a photo. On foot a second range comes from the program that our plan nam |
| M200.12 | X |  | 10 |  |  a model that scatters by 10% inside a photo), by .008 to .015 if the camera is tilted by .2 degrees |
| M208.1 | X |  | .025 |  | r plan allowed .025 for all ruler errors together. Whoever uses these sets to judge depth from singl |
| M214.1 | T |  | 5.3 |  | ### 5.3 How much two lines share on photos used before |
| M222.1 | T |  | 1 |  | 1 |
| M223.1 | T |  | 2 |  | 2 |
| M224.1 | T |  | 3 |  | 3 |
| M225.1 | T |  | 4 |  | 4 |
| M227.3 | R | N2_51_53_S1_S2 | 6.5 [−4.1, 15.7] |  | Gain (cut in mean /e/, %; positive = four lines better) of the four-line average (lines MoGe, Uni, FoundationGeo, Depth Pro, as in Table 3) over the largest Depth Pro 2 (not in the lines), seven bench |
| M235.1 | C | N2_51_53_S1_S2 | 23 |  | Number of drives (scenes at most 60 s apart count as one) behind DDAD's 50 scenes. |
| M235.2 | C | N2_51_53_S1_S2 | 5, | M148.5 | Number of drives behind the RELLIS-3D blocks. |
| M235.3 | R | N2_51_53_S1_S2 | 21 |  | Low end, over the three daggered sets (iBims-1, KITTI, FIORD), of the percentage of redraws of places in which the truth scatter needed to give the whole c_place is NOT larger than the largest error u |
| M235.4 | R | N2_51_53_S1_S2 | 30 |  | High end of the same range as M235.3 (% of redraws, over iBims-1, KITTI, FIORD). |
| M235.w1 | C | N2_51_53_S1_S2 | 10 |  | Number of exposed data sets in Table 4. |
| M235.w2 | M |  | 10 |  |  |
| M251.1 | R | N2_51_53_S1_S2 | .54 [.29, .79] |  | Mean over the seven benchmarks of c_place (correlation-type shared part of MoGe-line and Uni-line errors after removing each line's set mean), unknown camera, cut photos, places as in Table 4; 95% t i |
| M251.2 | R | N2_51_53_S1_S2 | .50 [.26, .73] |  | Same as M251.1 on whole (uncut) photos. |
| M251.3 | T |  | 0 |  | otos. It is above 0 on all seven and hangs on no single set. We worked it out when the values of the |
| M251.4 | R | N2_51_53_S1_S2 | .55 [.30, .80] |  | Mean c_place over seven benchmarks, unknown camera, cut photos, with places changed to real rooms on NYUv2, drives on DDAD and scenes on DIODE; t interval (6 df). |
| M251.5 | R | N2_51_53_S1_S2 | .51 [.28, .74] |  | Same as M251.4 on whole photos. |
| M251.6 | R | N2_51_53_S1_S2 | −.31 |  | Lower end of the 95% prediction interval for c_place of one further benchmark (t distribution from the seven set values, unknown camera). |
| M251.7 | R | N2_51_53_S1_S2 | .93 |  | Upper end of the same prediction interval as M251.6. |
| M251.w1 | R | N2_51_53_S1_S2 | 7 |  | Number of the seven benchmarks with c_place point value above 0 (unknown camera). |
| M251.w2 | R | N2_51_53_S1_S2 | 0 |  | Number of single benchmarks whose removal makes the mean c_place (t interval over the remaining sets, unknown camera) no longer above 0 ('hangs on no single set'). |
| M253.1 | C | N2_51_53_S1_S2 | 20 |  | Upper bound on the number of places of DIODE, ETH3D, RELLIS-3D and FIORD (20, 10, 20, 4). |
| M253.2 | T |  | 0, |  | values are above 0, but the intervals are too wide to tell. On KITTI the averages of the two lines h |
| M253.w1 | R | N2_51_53_S1_S2 | 5 |  | Number of the seven benchmarks on which c_place is shown (its interval over places lies above 0), unknown camera, cut photos. |
| M253.w2 | R | N2_51_53_S1_S2 | 5 |  | Number of the seven benchmarks with c_place interval above 0 on whole photos; claimed to be the same five sets as on cut photos. |
| M259.1 | T |  | 0, |  | erval lies above 0, and there the doubt counts. On DDAD and NYUv2 a scatter of only .034 [.022, .043 |
| M259.14 | R | N2_51_53_S1_S2 | 3 |  | HAMMER check: largest disagreement (%) between depth implied by the robot arm's movement and the measured depth ('to within 3%'); the test could not decide. |
| M259.15 | R | N2_51_53_S1_S2 | 1.4 |  | HAMMER check: in two scenes, disagreement (%) between a depth sensor and the measured depth ('to within 1.4%'). |
| M259.w1 | R | N2_51_53_S1_S2 | 6 |  | Number of the ten sets of Table 4 whose c_place interval lies above 0 (unknown camera, cut photos). |
| M259.w2 | C | N2_51_53_S1_S2 | 2 |  | Number of HAMMER scenes in which the depth-sensor comparison was made. |
| M261.1 | L |  | 2 |  |  an accuracy of 2 cm for the laser of KITTI [38], a precision (its spread, not an offset) under 1 cm |
| M261.2 | L |  | 1 |  | n offset) under 1 cm for that of DDAD [41]. One Kinect, the type of sensor behind NYUv2, matched a l |
| M261.3 | L |  | 1.5 |  |  near, by about 1.5 to 3% (our reading of a figure) [57]. None of this covers the calibration of sin |
| M261.4 | L |  | 3 |  | , by about 1.5 to 3% (our reading of a figure) [57]. None of this covers the calibration of single d |
| M261.5 | L |  | .12 |  |  inconsistent by .12 to .49 degrees in five drives of one day [59], the cars of DDAD were calibrated |
| M261.6 | L |  | .49 |  | y .12 to .49 degrees in five drives of one day [59], the cars of DDAD were calibrated anew between s |
| M261.w1 | L |  | 1 |  |  |
| M261.w2 | L |  | 3 |  |  |
| M261.w3 | L |  | 2 |  |  |
| M261.w4 | L |  | 5 |  |  |
| M261.w5 | L |  | 1 |  |  |
| M261.w6 | C | N2_51_53_S1_S2 | 2 |  | Number of attempts by the project to check the DDAD laser against the movement of the car ('twice'), both undecided (experiments X20 and its pilot2). |
| M263.1 | R | N2_51_53_S1_S2 | .09 |  | NYUv2, descriptive: low value of the fraction of what the MoGe and Uni lines share from place to place that runs through the camera guesses alone, the guess part being each line's error without camera |
| M263.2 | R | N2_51_53_S1_S2 | .10 |  | High value of the same range as M263.1 (NYUv2, guesses-alone fraction). |
| M263.3 | R | N2_51_53_S1_S2 | .30 |  | NYUv2: fraction of the place-to-place shared part running through the guesses alone plus the mixed terms (guess times with-camera error) that a wrong truth may reach. |
| M263.4 | A | N2_51_53_S1_S2 | .70 |  | Complement 1 − .30 of the fraction through the guesses including the mixed part. |
| M263.5 | A | N2_51_53_S1_S2 | .90 |  | Complement 1 − .10 (about 1 − .09 to .10) of the fraction through the guesses alone. |
| M263.6 | R | N2_51_53_S1_S2 | .06 |  | NYUv2: low end of the guesses-alone fraction (as M263.1) over other groupings of photos into places. |
| M263.7 | R | N2_51_53_S1_S2 | .10 |  | NYUv2: high end of the guesses-alone fraction over other place groupings. |
| M263.8 | T |  | 0, |  |  other ways the two are .06 to .10, sometimes with an interval that includes 0, and .21 to .44.) [E] |
| M263.9 | R | N2_51_53_S1_S2 | .21 |  | NYUv2: low end, over other place groupings, of the fraction through guesses including the mixed part (as M263.3). |
| M263.10 | R | N2_51_53_S1_S2 | .44 |  | NYUv2: high end of the same range as M263.9. |
| M267.8 | T |  | 0 |  | camera c is above 0 with its interval on only four of the ten sets (on whole photos on KITTI too, S8 |
| M267.9 | T |  | 0 |  | DIODE it is below 0 (−.52 [−.78, −.13]). Over the seven benchmarks c_place is then .52 [.08, .96], b |
| M267.10 | R | N2_51_53_S1_S2 | −.52 [−.78, −.13] |  | c_place of MoGe and Uni lines on DIODE with the true camera, cut (loader) photos (no change on DIODE), places = 20 scans; 95% interval over places. |
| M267.11 | R | N2_51_53_S1_S2 | .52 [.08, .96] |  | Mean c_place over the seven benchmarks with the true camera, cut photos; 95% t interval over the seven set values (6 df). |
| M267.w1 | R | N2_51_53_S1_S2 | 1 |  | True camera: the seven-benchmark mean c_place interval includes 0 whenever any single benchmark other than DIODE is left out (6 of 6 leave-one-out cases not shown). |
| M269.5 | T |  | 0 |  | , 18.9], includes 0 if KITTI, ZEDD or iBims-1 is left out. On no set did the average clearly beat th |
| M269.6 | R | N2_51_53_S1_S2 | 23.2 [14.3, 28.7] |  | NYUv2, true camera: cut (%) in root mean square error of the average of the two lines against the better line (chosen afterwards/per draw), cut photos; positive = average better; interval over places. |
| M269.7 | R | N2_51_53_S1_S2 | 37.9 [18.4, 50.8] |  | KITTI, true camera: same cut in RMSE of the two-line average against the better line. |
| M269.8 | R | N2_51_53_S1_S2 | 11.7 [6.5, 21.9] |  | iBims-1, true camera: amount (%) by which the two-line average's RMSE is worse than the better line's (negative of the cut). |
| M269.9 | R | N2_51_53_S1_S2 | 63.3 [56.0, 72.6] |  | RELLIS-3D, true camera: amount (%) by which the two-line average's RMSE is worse than the better line's. |
| M269.w1 | R | N2_51_53_S1_S2 | 6 |  | Number of the ten sets on which the MoGe line alone has a lower root mean square error than the average of the MoGe and Uni lines, unknown camera, cut photos. |
| M269.w2 | R | N2_51_53_S1_S2 | 0 |  | Number of the ten sets on which the two-line average is clearly better (interval of the RMSE cut above 0) than the better line of that set, unknown camera, cut photos. |
| M271.1 | T |  | 5.4 |  | ### 5.4 On seven benchmarks, one constant is a strong opponent |
| M273.3 | R | N3_54_56_S3_S5_6 | .0469 |  | The same size constant for MoGe-2 (ln units, added to ln depth) fitted at MoGe-2's normal (full) token setting, unknown camera, on the 165 places outside the seven benchmarks (S3). |
| M273.5 | R | N3_54_56_S3_S5_6 | .04074 |  | Unrounded size constant for MoGe-2 (ln units, moves predictions farther), fitted at the reduced setting, unknown camera, on 165 places outside the seven benchmarks (S3). |
| M273.6 | R | N3_54_56_S3_S5_6 | .0407 | M273.5 | The same constant rounded to four decimals, as used in sections 5.5 and S8. |
| M273.w1 | M |  | 1 |  |  |
| M273.w2 | R | N3_54_56_S3_S5_6 | 5 |  | Number of benchmarks (DIODE among them) whose individual removal makes the gain of the leave-one-set-out fitted constant (4.2% [.6, 8.5] on the published MoGe-2 run, unknown camera) not shown. |
| M275.2 | L |  | 14.70 |  | th error from 14.70% (MoGe-3) to 12.64%.                                           Our network met t |
| M275.3 | L |  | 12.64 |  | % (MoGe-3) to 12.64%.                                           Our network met two of its three con |
| M275.5 | C | N3_54_56_S3_S5_6 | 6 |  | Number of training families with held-out places on which the size network was compared with MoGe-2. |
| M275.w1 | C | N3_54_56_S3_S5_6 | 7 |  | Number of data families among the 2,295 training places of the size network. |
| M275.w2 | M |  | 3 |  |  |
| M275.w3 | R | N3_54_56_S3_S5_6 | 2 |  | Number of the size network's preset conditions that were met. |
| M275.w4 | M |  | 3 |  |  |
| M277.3 | R | N3_54_56_S3_S5_6 | 7.1 [1.3, 12.3] |  | BASE. Gain (%) of the trained size network over MoGe-2 plus one constant (.0407), six benchmarks (HAMMER left out), U, cut photos; 95% interval over places [1.3, 12.3]; positive = network has less siz |
| M277.w1 | C | N3_54_56_S3_S5_6 | 4 | M511.1 | Number of places of the FIORD set as used in the later-set test. |
| M277.w2 | C | N3_54_56_S3_S5_6 | 2 |  | Number of known leaks in the trained network's test data (posters shared between ARKitScenes homes; held-out Argoverse 2 drives near training frames). |
| M281.1 | T |  | 5.5 |  | ### 5.5 Two controls for a gain in size |
| M297.3 | T |  | 5.4 |  | .141 here and in 5.4, where places count equally within a set, and .146 in 5.1, where photos do. Her |
| M297.4 | R | N3_54_56_S3_S5_6 | .146 |  | MoGe-2 mean size error /e/, seven benchmarks, U, cut photos, photos counting equally within a set and sets equally (weighting of section 5.1). |
| M297.5 | T |  | 5.1 |  |  set, and .146 in 5.1, where photos do. Here we use its published run, in 5.4 mostly our own, so the |
| M297.6 | T |  | 5.4 |  | blished run, in 5.4 mostly our own, so the same constant gives 7.9% here and 7.6% there. ‡ In the fi |
| M297.w1 | R | N3_54_56_S3_S5_6 | 1 |  | Number of entries in the first four numeric columns of Table 5 (7 rows) whose verdict also holds with the benchmarks as the sample (t interval over the seven per-set gains, 6 df, excludes 0). |
| M299.1 | T |  | 0 |  | s no longer exclude 0. Over MoGe-2, UniK3D-L has 11.5 [−.3, 22.0], Depth Pro 2 L 8.0 [−.4, 15.3] and |
| M299.w1 | R | N3_54_56_S3_S5_6 | 4 |  | Number of intervals in Table 5 columns 1-2 (over MoGe-2; over MoGe-2 plus one constant; U) that exclude 0 on seven benchmarks but include 0 on six (without DIODE). |
| M301.1 | M |  | 3,600 |  | model allows, 3,600 for MoGe-2 (section 3.2). With about 1,200, three verdicts go firmly to "not sho |
| M301.2 | M |  | 1,200, |  | . With about 1,200, three verdicts go firmly to "not shown" and none turns round: UniK3D-L's lead wi |
| M301.3 | R | N3_54_56_S3_S5_6 | 7.7 [−1.6, 15.8] |  | BASE. Gain of UniK3D-L over MoGe-2, U, cut photos, seven benchmarks, about 1,200 tokens; place interval [-1.6, 15.8]. |
| M301.4 | R | N3_54_56_S3_S5_6 | −8.7 [−23.0, 2.8] |  | BASE. Gain of FoundationGeo-1.1 over MoGe-2 with true camera (K) for both, cut photos, seven benchmarks, about 1,200 tokens; negative = worse; interval [-23.0, 2.8]. |
| M301.5 | R | N3_54_56_S3_S5_6 | 2.0 [−3.9, 7.4] |  | BASE. Gain of MetricAnything over MoGe-2 plus one constant, U, whole photos (DIODE unchanged), seven benchmarks, about 1,200 tokens; interval [-3.9, 7.4]. |
| M301.6 | R | N3_54_56_S3_S5_6 | 6.6 [−4.1, 16.3] |  | BASE. Gain of FoundationGeo-1.1 over MoGe-2, U, about 1,200 tokens, seven benchmarks; interval [-4.1, 16.3]. |
| M301.w1 | R | N3_54_56_S3_S5_6 | 3 |  | With about 1,200 image tokens (instead of the maximum), number of verdicts that go firmly from shown to not shown (among models we ran, compared as in Table 5 and on whole photos). |
| M301.w2 | R | N3_54_56_S3_S5_6 | 0 |  | With about 1,200 tokens, number of verdicts that reverse direction (shown lead becomes shown loss or the reverse). |
| M305.2 | T |  | 0, |  | n interval above 0, and two of them, MetricAnything and the largest Depth Pro 2, still beat MoGe-2 p |
| M305.8 | C | N3_54_56_S3_S5_6 | 18 |  | Number of published runs of [1] compared with MoGe-2 (the related runs of Table 5). |
| M305.w1 | R | N3_54_56_S3_S5_6 | 2 |  | Of the published runs with an interval above 0 over plain MoGe-2, number that also beat MoGe-2 plus the constant with interval above 0 (MetricAnything, largest Depth Pro 2); U, cut, seven benchmarks. |
| M306.1 | C | N3_54_56_S3_S5_6 | 6 |  | Number of DIODE scenes among the photos used (alternative place unit instead of 20 scans). |
| M306.2 | M |  | 5 |  | ntil chance gives 5% false decisions, five becomes four (S9).                       Section S9 (Tabl |
| M306.w1 | R | N3_54_56_S3_S5_6 | 4 |  | Number of the 18 runs beating plain MoGe-2 with interval above 0 (U, cut, seven benchmarks) when DIODE places are its 6 scenes. |
| M306.w2 | R | N3_54_56_S3_S5_6 | 3 |  | Number of the 18 runs beating MoGe-2 plus one constant with interval above 0 when ETH3D is left out (U, cut). |
| M306.w3 | R | N3_54_56_S3_S5_6 | 1 |  | Number of the 18 runs beating MoGe-2 with interval above 0 with true camera when KITTI is left out, and likewise when HAMMER is left out (1 in each). |
| M306.w4 | R | N3_54_56_S3_S5_6 | 4 |  | Number of the 18 runs beating plain MoGe-2 (U, cut) after intervals are widened so that chance gives 5% false decisions. |
| M307.1 | R | N3_54_56_S3_S5_6 | −1.2 [−8.5, 5.5] |  | BASE. Gain of MetricAnything over MoGe-2 plus one constant, U, cut, five benchmarks (DDAD and KITTI left out); interval [-8.5, 5.5]. |
| M308.2 | T |  | 0, |  | n interval above 0, with or without DIODE.                             Of the five leads, two become |
| M308.w1 | C | N3_54_56_S3_S5_6 | 3 |  | Number of locked ETH3D scenes included in the per-set averages of [1]. |
| M309.1 | C | N3_54_56_S3_S5_6 | 18 | M305.8 | Number of published runs compared. |
| M309.2 | R | N3_54_56_S3_S5_6 | 19.6 [−17.9, 45.1] |  | Benchmarks as sample: middle (typical per-set gain) and t interval (6 df) [-17.9, 45.1] of the gain of the largest Depth Pro 2 over MoGe-2 across seven benchmarks, U, cut. |
| M309.4 | R | N3_54_56_S3_S5_6 | 5.4 [−4.8, 14.7] |  | Same statistic (benchmarks as sample, t interval [-4.8, 14.7]) for MoGe-2 plus one constant over MoGe-2, U, cut. |
| M309.5 | R | N3_54_56_S3_S5_6 | −17.0 [−28.6, −6.4] |  | Same statistic for MoGe-2 plus the constant over MoGe-2 with true camera, cut photos, seven benchmarks; interval [-28.6, -6.4]. |
| M309.6 | R | N3_54_56_S3_S5_6 | 10 |  | Among pairs of a larger and a smaller size of one model in the published runs, number decided (benchmarks-as-sample t interval excludes 0), U, seven benchmarks. |
| M309.7 | C | N3_54_56_S3_S5_6 | 13 |  | Number of larger/smaller size pairs of one model among the published runs. |
| M309.8 | A | N3_54_56_S3_S5_6 | 21 |  | Number of pairs of seven models: 7*6/2. |
| M309.w1 | R | N3_54_56_S3_S5_6 | 0 |  | Number of the 18 runs shown ahead of MoGe-2 with benchmarks as the sample (t interval over seven per-set gains, 6 df), U. |
| M309.w2 | R | N3_54_56_S3_S5_6 | 7 |  | Number of the seven benchmarks on which the constant raises MoGe-2's error with the true camera (cut). |
| M309.w3 | R | N3_54_56_S3_S5_6 | 0 |  | Number of the 21 pairs of the seven newer large models decided with benchmarks as sample (U). |
| M309.w4 | C | N3_54_56_S3_S5_6 | 7 |  | Number of newer large models among the published runs used for pairwise comparison. |
| M311.1 | T |  | 0 |  | rval that excludes 0. This fits [1]: with the true camera most of MoGe-2's too-near tendency is gone |
| M311.w1 | R | N3_54_56_S3_S5_6 | 10 |  | Number of the ten exposed sets on which the constant raises MoGe-2's mean /e/ with true camera, cut photos. |
| M311.w2 | R | N3_54_56_S3_S5_6 | 7 |  | Of those ten sets, number where the raise has a 95% place interval excluding 0. |
| M312.1 | R | N3_54_56_S3_S5_6 | 18 |  | Number of shown leads of the eight models over five others (the eight minus MoGe-2 etc.), before any constant; of these one is lost when the older model alone gets its own constant. |
| M312.2 | R | N3_54_56_S3_S5_6 | 4.2 [.6, 8.5] |  | BASE. Gain of MoGe-2 plus its own constant (fitted on the other six benchmarks, refitted in every draw) over plain MoGe-2, U, cut, seven benchmarks; interval [.6, 8.5]. |
| M312.3 | R | N3_54_56_S3_S5_6 | 5.0 [.6, 9.9] |  | BASE. Same own-constant gain over itself for MoGe-3; interval [.6, 9.9]. |
| M312.5 | R | N3_54_56_S3_S5_6 | −5.1 [−8.2, −2.8] |  | BASE. Same own-constant gain over itself for Depth Pro (negative = harm); interval [-8.2, -2.8]. |
| M312.w1 | M |  | 8 |  |  |
| M312.w2 | R | N3_54_56_S3_S5_6 | 4 |  | Among eight published models, number of shown leads over plain MoGe-2 (U, cut, seven benchmarks) when no model has a constant. |
| M312.w3 | R | N3_54_56_S3_S5_6 | 3 |  | Of those leads, number no longer shown once MoGe-2 alone gets its own constant (fitted on the other six benchmarks). |
| M312.w4 | C | N3_54_56_S3_S5_6 | 5 |  | Number of other models (besides MoGe-2) over which those 18 leads are counted. |
| M312.w5 | R | N3_54_56_S3_S5_6 | 1 |  | Of those 18 leads, number no longer shown when the older model alone gets its own constant. |
| M314.w1 | M |  | 4 |  |  |
| M315.4 | R | N3_54_56_S3_S5_6 | 24 |  | Number of published runs with true camera whose signed error on HAMMER is positive (scene too far), cut photos. |
| M315.5 | C | N3_54_56_S3_S5_6 | 25 |  | Number of published runs of [1] with the true camera. |
| M316.4 | R | N3_54_56_S3_S5_6 | −3.0 [−9.6, 2.8] |  | BASE. Gain of MetricAnything over MoGe-2 plus one constant, U, whole photos, without DDAD and KITTI; interval [-9.6, 2.8]. |
| M316.8 | T |  | 0 |  |  (9.5% [−.0, 18.1]; above 0 in 466 of 600 repeats), and no change is shown (−2.3 points [−5.0, .2]). |
| M316.10 | M |  | 600 |  |  (9.5% [−.0, 18.1]; above 0 in 466 of 600 repeats), and no change is shown (−2.3 points [−5.0, .2]). |
| M316.w1 | R | N3_54_56_S3_S5_6 | 1 |  | Of the four rerun models, number also shown ahead of MoGe-2 plus one constant on whole photos, U (MetricAnything only). |
| M317.w1 | R | N3_54_56_S3_S5_6 | 0 |  | Number of the four rerun models shown ahead of MoGe-2 with true camera on whole photos, seven benchmarks. |
| M320.w1 | C | N3_54_56_S3_S5_6 | 0 |  | Number of other published evaluations looked at (besides [1], [11], [12] family) that cut the photo with the true camera. |
| M324.1 | T |  | 5.6 |  | ### 5.6 What we tried for better size, and what became of it |
| M330.8 | C | N3_54_56_S3_S5_6 | 3 |  | Lower count of tests passed when the 33 tested ideas are judged by the written rules alone (26 rejected, 3 or 4 passed). |
| M330.9 | C | N3_54_56_S3_S5_6 | 4 |  | Upper count of tests passed by the written rules alone. |
| M330.w1 | C | N3_54_56_S3_S5_6 | 4 |  | Number of idea tests in which the second agent's verdict overruled the written rule. |
| M331.1 | M |  | 15 |  | . Ruled not passed, because the plan had called ETH3D too small. Argoverse 2 got several times worse |
| M331.w1 | M |  | 1 |  |  |
| M332.w1 | C | N3_54_56_S3_S5_6 | 10 |  | Number of ETH3D scenes used in the size-sharing test. |
| M332.w2 | R | N3_54_56_S3_S5_6 | 5 |  | Ratio of size error with sharing to without, on Argoverse 2 (about 5 times as large). |
| M333.w1 | C | N3_54_56_S3_S5_6 | 2 |  | Number of camera kinds in the training places of the small size network. |
| M334.w1 | R | N3_54_56_S3_S5_6 | 1 |  | Number of the three pre-set conditions the larger size network failed. |
| M335.1 | R | N3_54_56_S3_S5_6 | .04 |  | Smallest rise in signed ln error e (farther) among the four models that came out farther, photos cut to half view angle vs original, K. |
| M335.2 | R | N3_54_56_S3_S5_6 | .08 |  | Largest rise in signed e among those four models (same test). |
| M335.w1 | M |  | .5 |  |  |
| M335.w2 | R | N3_54_56_S3_S5_6 | 4 |  | Number of the five models whose photos came out farther after the half-angle cut. |
| M335.w3 | C | N3_54_56_S3_S5_6 | 5 |  | Number of models in the narrow-lens test. |
| M335.w4 | R | N3_54_56_S3_S5_6 | 0 |  | Number of the five models whose shift reached the bar .10, with and without DIODE. |
| M337.2 | M |  | 60 |  | pilot cases, where 60% were needed, because surfaces run on. This says nothing about the idea itself |
| M339.w1 | C | N3_54_56_S3_S5_6 | 5 |  | Number of corrections of the focal guess calculated (meant to steady MoGe-2 under zoom). |
| M341.5 | R | N3_54_56_S3_S5_6 | −85 |  | One Argoverse 2 comparison (gain, %) as scored with depth maps read half a cell off. |
| M341.6 | R | N3_54_56_S3_S5_6 | −4 |  | The same Argoverse 2 comparison after correcting the half-cell offset. |
| M341.10 | R | N3_54_56_S3_S5_6 | 68 |  | Lowest share (%) of the 43 audited failed tests whose interval lies wholly on the failing side of their bar, over other readings of the audit rules. |
| M341.11 | R | N3_54_56_S3_S5_6 | 73 |  | Highest such share (%) over other readings. |
| M341.12 | M |  | 80 |  | s of the rules); 80% was needed to let the count of rejections stand. Of the 31, 17 tried a weaker s |
| M341.13 | R | N3_54_56_S3_S5_6 | 31, |  | Number of the 43 audited tests with interval wholly on the failing side of the bar. |
| M341.w1 | C | N3_54_56_S3_S5_6 | .5 |  | Share of the 33 tested ideas of Table 6 row 1 that used the shared program with the half-cell offset (about half, about 18 of 33). |
| M345.w1 | M |  | .5 |  |  |
| M345.w2 | C | N3_54_56_S3_S5_6 | 5 |  | Lower bound on further looks at the judging half named by the records but not in the log. |
| M347.1 | M |  | 1.5 |  |  errors at most 1.5 times as spread out as those of the four-model average, a correlation with its e |
| M347.2 | M |  | .3 |  | relation with its errors of at most .3, and an answer for enough photos (50%, for real objects 30%). |
| M347.3 | M |  | 50 |  | relation with its errors of at most .3, and an answer for enough photos (50%, for real objects 30%). |
| M347.4 | M |  | 30 |  | relation with its errors of at most .3, and an answer for enough photos (50%, for real objects 30%). |
| M347.w1 | C | N3_54_56_S3_S5_6 | 3 |  | Number of other sources of size asked for a second opinion. |
| M361.1 | R | N3_54_56_S3_S5_6 | .24 |  | Size error (ln units) of the painted-figure source itself when given true depth and focal length, 100-photo test. |
| M361.2 | R | N3_54_56_S3_S5_6 | .16 |  | Size error (ln) of the average of four models, U, for comparison with the .24. |
| M361.w1 | R | N3_54_56_S3_S5_6 | 3 |  | Number of the three second-opinion sources that broke at least one limit in Table 7. |
| M365.1 | T |  | 6 |  | ## 6. Limits |
| M369.w1 | R | N3_54_56_S3_S5_6 | 2 |  | Number of main results that hold with benchmarks as the sample (harm of the constant with true camera on cut photos; the place part). |
| M370.1 | R | N3_54_56_S3_S5_6 | 10 |  | Effective number of separate places of NYUv2 under a model of chance shared by neighbouring places. |
| M370.2 | R | N3_54_56_S3_S5_6 | 15 |  | Effective number of separate places of DDAD under the same neighbour model. |
| M370.3 | M |  | 157 |  | ate places, not 157 and 50; for DDAD we did not test this reading.        And in made-up cases in wh |
| M370.4 | M |  | 50 |  | aces, not 157 and 50; for DDAD we did not test this reading.        And in made-up cases in which no |
| M370.5 | R | N3_54_56_S3_S5_6 | 7.7 |  | False-alarm rate (%) of single 95% place intervals in made-up cases where no run is truly ahead. |
| M370.6 | C | N3_54_56_S3_S5_6 | 18 | M305.8 | Number of runs in the common band (section 5.5). |
| M370.7 | R | N3_54_56_S3_S5_6 | 17 |  | False-alarm rate (%) of one common (simultaneous) band over the 18 runs in the same made-up cases. |
| M370.8 | M |  | 5 |  | on 5.5 in 17%, where 5% were meant.        So an interval that ends close to 0 says little (S9). [E] |
| M370.9 | T |  | 0 |  | on 5.5 in 17%, where 5% were meant.        So an interval that ends close to 0 says little (S9). [E] |
| M371.4 | R | N3_54_56_S3_S5_6 | 3 |  | Bound (%) within which the HAMMER measured depth agreed with our independent test. |
| M371.w1 | C | N3_54_56_S3_S5_6 | 2 |  | Number of checks of the DDAD laser against the car's movement that could not decide. |
| M372.1 | L |  | 887 |  | length of 887 pixels, the makers' own photos about 1,336 in width and 1,321 in height (S6); others h |
| M372.4 | C | N3_54_56_S3_S5_6 | 1,321 |  | DIODE focal length in pixels in height, as measured from the makers' own photos. |
| M373.1 | M |  | 380 |  |  width of 380 pixels the makers' defaults gave nearer depths than ours on 32 exposed photos, on aver |
| M373.w1 | R | N3_54_56_S3_S5_6 | 5 |  | Number of benchmarks on which the place part is shown (interval above 0), the same five on cut and on whole photos, U. |
| M374.1 | M |  | 20 |  | us each, and the 20 blocks of RELLIS-3D come from five drives.        FIORD was published without me |
| M374.w1 | C | N3_54_56_S3_S5_6 | 5 |  | Number of drives the RELLIS-3D blocks come from. |
| M374.w2 | C | N3_54_56_S3_S5_6 | 2 |  | Number of readers who later saw the depth beside the things (RELLIS-3D and FIORD photos). |
| M375.w1 | C | N3_54_56_S3_S5_6 | 2 |  | Number of runs of the trained network run a second time (on 120 photos). |
| M375.w2 | C | N3_54_56_S3_S5_6 | 3 |  | Total number of runs of the trained network. |
| M377.w1 | C | N3_54_56_S3_S5_6 | 4 |  | Number of cases in which we saw averages holding photos of locked ETH3D scenes. |
| M377.w2 | C | N3_54_56_S3_S5_6 | 2 |  | Number of those cases that held all 81 locked scenes. |
| M379.w1 | C | N3_54_56_S3_S5_6 | 1 |  | Number of people who set the mission. |
| M379.w2 | C | N3_54_56_S3_S5_6 | 0 |  | Number of persons outside the project who reviewed the results. |
| M383.1 | T |  | 7 |  | ## 7. Conclusion |
| M386.1 | R | N1_front_methods | .54 [.29, .79] |  | Place part c_place (c after subtracting each line's set average; c = 2 mean(ab)/(mean a^2 + mean b^2)) of the MoGe and Uni lines, U, averaged over the seven benchmarks; interval [.29, .79]. |
| M386.2 | T |  | 1 |  | r the benchmarks (1 = full agreement) and is positive on all seven, with an interval above 0 on five |
| M386.3 | T |  | 0 |  | an interval above 0 on five, on HAMMER only just. A new benchmark may show none, and with the true c |
| M386.w1 | R | N1_front_methods | 7 |  | Number of the ten sets on which the check of whether measured depth lies on the things could not decide. |
| M390.w1 | C | N1_front_methods | 5 |  | Number of models run on the new photos of Table 1. |
| M392.1 | R | N1_front_methods | 23.2 [14.3, 28.7] |  | Gain of the average of the two lines over the better line (chosen again in each draw), K, NYUv2; place interval [14.3, 28.7]. |
| M392.2 | R | N1_front_methods | 37.9 [18.4, 50.8] |  | Same on KITTI, K; interval [18.4, 50.8]. |
| M392.w1 | R | N1_front_methods | 2 |  | Number of the ten sets on which the average of the two lines clearly beats the better line with true camera. |
| M394.2 | T |  | 0, |  | n interval above 0, two still did against MoGe-2 plus the constant (the largest Depth Pro 2 and Metr |
| M394.w1 | R | N1_front_methods | 2 | M305.w1 | Number of the 18 runs still ahead of MoGe-2 plus one constant with interval above 0, U, cut. |
| M394.w2 | R | N1_front_methods | 2 |  | Number of runs ahead of MoGe-2 when every model has its own constant (the same two, clearly). |
| M394.w3 | R | N1_front_methods | 0 | M309.w1 | Number of leads over MoGe-2 that hold with the benchmarks as the sample (U). |
| M396.w1 | M |  | 8 | M312.w1 |  |
| M396.w2 | R | N1_front_methods | 7 | M309.w2 | Number of the seven benchmarks on which the constant raises MoGe-2's error with true camera, cut. |
| M396.w3 | R | N1_front_methods | 2 |  | Ratio of MoGe-2's size error with true camera to without on RELLIS-3D ('doubled'; .234 to .479). |
| M475.w1 | C | N2_51_53_S1_S2 | 7 |  | Number of lines in the true-camera count with FoundationGeo as its own line. |
| M475.w2 | C | N2_51_53_S1_S2 | 4 |  | Number of those lines that are the lines of Table 3. |
| M475.w3 | C | N2_51_53_S1_S2 | 7 |  | Number of places of HAMMER. |
| M477.1 | A | N2_51_53_S1_S2 | 171 |  | Number of pairs among 19 runs: 19*18/2. |
| M477.2 | C | N2_51_53_S1_S2 | 19 |  | Number of published runs with unknown camera used in the pair regression. |
| M477.6 | T |  | 0 |  | io is taken over all sets, not set by set, all three intervals include 0. We draw no conclusion. [E] |
| M477.w1 | M |  | 3 |  |  |
| M477.w2 | R | N2_51_53_S1_S2 | 3 |  | Number of the three label-effect intervals that include 0 when the error ratio is taken over all sets rather than set by set. |
| M479.2 | M |  | .50 |  | wer end at least .50) or at most .625 of it (upper end). It showed neither, so this is no finding. F |
| M479.3 | M |  | .625 |  | 50) or at most .625 of it (upper end). It showed neither, so this is no finding. Faults of the depth |
| M479.w1 | C | N2_51_53_S1_S2 | 0 |  | Number of the small network's training sources listed by any of the four averaged models. |
| M479.w2 | R | N2_51_53_S1_S2 | 0 |  | Number of the two test criteria met (interval lower end at least .50; upper end at most .625) for the repeated share .63 [.25, .97]. |
| M479.w3 | C | N2_51_53_S1_S2 | 4 |  | Number of such small networks built. |
| M485.w1 | C | N2_51_53_S1_S2 | 5 |  | Number of models in the average of section 5.1 that gains 33.3% over MoGe-2. |
| M485.w2 | C | N2_51_53_S1_S2 | 10 | M332.w1 | Number of ETH3D scenes used on whole photos in the camera-and-averaging comparison. |
| M485.w3 | C | N2_51_53_S1_S2 | 2 |  | Number of those three sets (ARKitScenes, Argoverse 2) that are training data of all four averaged models. |
| M485.w4 | R | N2_51_53_S1_S2 | 1 |  | Share (all = 1) of the 28.1% worsening on the three Table 1 sets that comes from RELLIS-3D. |
| M493.w1 | M |  | 3 |  |  |
| M495.1 | M |  | 5 |  | Better than MoGe-2 at held-out places of at least 5 of 6 training families |
| M495.2 | M |  | 6 |  | Better than MoGe-2 at held-out places of at least 5 of 6 training families |
| M496.1 | M |  | 8 |  | At least 8% less size error on the seven benchmarks, interval above 0 |
| M496.2 | T |  | 0 |  | At least 8% less size error on the seven benchmarks, interval above 0 |
| M497.1 | T |  | 0, |  | Better than MoGe-2 plus one constant, interval above 0, for two versions of the constant |
| M497.w1 | M |  | 2 |  |  |
| M500.6 | M |  | 6 |  | arlier version of the rule (6 of 7 families and 8% on the benchmarks) the network would have passed. |
| M500.7 | M |  | 7 |  | arlier version of the rule (6 of 7 families and 8% on the benchmarks) the network would have passed. |
| M500.8 | M |  | 8 | M496.1 | arlier version of the rule (6 of 7 families and 8% on the benchmarks) the network would have passed. |
| M500.10 | T |  | 0 |  | interval includes 0 (8.2% [−5.2, 19.3]). Two leaks are known: posters shared between homes in ARKitS |
| M500.14 | M |  | 30 |  | 2 drives within 30 m of a training frame.        Without them it is still 5 of 6, but ARKitScenes th |
| M500.w1 | C | N3_54_56_S3_S5_6 | 6 |  | Number of training families counted in the first condition. |
| M500.w2 | C | N3_54_56_S3_S5_6 | 1 |  | Number of check places of the CARLA family. |
| M500.w3 | C | N3_54_56_S3_S5_6 | 3 | M375.w2 | Number of runs of the trained network with different random starts. |
| M500.w4 | C | N3_54_56_S3_S5_6 | 2 | M277.w2 | Number of known leaks. |
| M511.1 | C | N3_54_56_S3_S5_6 | 4 |  | Number of places of FIORD. |
| M511.2 | C | N3_54_56_S3_S5_6 | 5 | M374.w1 | Number of drives of RELLIS-3D. |
| M521.1 | T |  | 1 |  | eeded; a slope of 1 is right and 0 is useless. Inside a data set the slope is .48 at held-out places |
| M521.2 | T |  | 0 |  | of 1 is right and 0 is useless. Inside a data set the slope is .48 at held-out places of its own tra |
| M522.2 | R | N3_54_56_S3_S5_6 |  [5.1, 12.9] |  | Gain in size error over MoGe-2 (%, unknown camera, cut photos, seven benchmarks; photos equal within a place, places within a set, sets equal) from the single best constant log-depth shift chosen in h |
| M527.2 | C | N3_54_56_S3_S5_6 | 81 |  | Number of photos in the three ETH3D scenes locked for later use (records of the locked partition). |
| M527.3 | T |  | 1 |  | os, twice all 81. (1) In one check of baselines, published results of five models were averaged over |
| M527.5 | T |  | 2 |  | 454 ETH3D photos. (2) An average of Metric3D over the same 454 photos stood in our own archive, made |
| M527.6 | C | N3_54_56_S3_S5_6 | 454 |  | Number of photos in the full ETH3D benchmark over which published results of five models (and, separately, an archived Metric3D average) were averaged. |
| M527.7 | T |  | 3 |  | verages with them (3) in the work behind the last row of Table 6, where we counted again without the |
| M527.8 | T |  | 4 |  | without them, and (4) in a search of old records. No number for a locked scene alone was shown, noth |
| M527.w1 | C | N3_54_56_S3_S5_6 | 3 |  | Number of ETH3D scenes locked for later use. |
| M527.w2 | C | N3_54_56_S3_S5_6 | 1 |  | Number of baseline checks in which published results were averaged over all ETH3D photos (project records of sightings of locked photos). |
| M527.w3 | C | N3_54_56_S3_S5_6 | 5 |  | Number of models whose published results were averaged over all 454 ETH3D photos in the baseline check. |
| M527.w4 | C | N3_54_56_S3_S5_6 | 1 |  | Number of small trials in which the nine locked photos were used in training and test parts after the lock (then repeated without them). |
| M527.w5 | C | N3_54_56_S3_S5_6 | 4 |  | Number of sightings of averages holding locked photos, all of which break the project's rule when read strictly. |
| M528.1 | M |  | 4 |  | mily bar went from 4 of 5 to 6 of 7 to 5 of 6, with one simulated family taken out of the count; the |
| M528.2 | M |  | 5 |  | ar went from 4 of 5 to 6 of 7 to 5 of 6, with one simulated family taken out of the count; the compa |
| M528.3 | M |  | 6 |  | nt from 4 of 5 to 6 of 7 to 5 of 6, with one simulated family taken out of the count; the comparison |
| M528.4 | M |  | 7 |  | om 4 of 5 to 6 of 7 to 5 of 6, with one simulated family taken out of the count; the comparison with |
| M528.5 | M |  | 5 |  |  of 5 to 6 of 7 to 5 of 6, with one simulated family taken out of the count; the comparison with one |
| M528.6 | M |  | 6, |  | o 6 of 7 to 5 of 6, with one simulated family taken out of the count; the comparison with one consta |
| M528.w1 | M |  | 1 |  |  |
| M528.w2 | C | N3_54_56_S3_S5_6 | 2 |  | Number of the network's training runs started before the winning setting had been chosen. |
| M528.w3 | M |  | 3 |  |  |
| M530.1 | M |  | 8 |  | ur models and the 8% of Table 1, which were fixed after the seven benchmarks had been scored, for th |
| M530.w1 | M |  | 4 |  |  |
| M530.w2 | T |  | 7 |  |  |
| M530.w3 | M |  | 2 |  |  |
| M531.1 | R | N3_54_56_S3_S5_6 | 23 |  | Share (%) of simulated trials, on made-up on-foot data containing no fault, that passed the project's ruler-error limit. |
| M531.w1 | C | N3_54_56_S3_S5_6 | 9 |  | Number of trial photos on which the laser points were drawn before the test was stopped. |
| M531.w2 | C | N3_54_56_S3_S5_6 | 4 |  | Number of scenes (no longer on the test lists) from which those nine trial photos came. |
| M531.w3 | M |  | 2 |  |  |
| M531.w4 | T |  | 1 |  |  |
| M531.w5 | M |  | 1 |  |  |
| M531.w6 | C | N3_54_56_S3_S5_6 | 1 |  | Number of choices of scenes for checking the laser that had been withdrawn before any measurement. |
| M532.5 | M |  | .020 |  |  ruler error of .020 (.13 and .68; at .025: .07 and .68). Each old set in turn stood for the new set |
| M532.8 | M |  | .025 |  | .13 and .68; at .025: .07 and .68). Each old set in turn stood for the new set of its kind (KITTI, D |
| M532.w1 | M |  | 2 |  |  |
| M532.w2 | T |  | 1 |  |  |
| M532.w3 | A | N3_54_56_S3_S5_6 | 7 |  | Number of old sets standing for the walk: the ten exposed sets minus KITTI, DDAD and RELLIS-3D. |
| M532.w4 | M |  | 2 |  |  |
| M532.w5 | M |  | 3 |  |  |
| M533.2 | C | N3_54_56_S3_S5_6 | 43 |  | Number of tests covered by the audit reported in section 5.6. |
| M533.w1 | C | N3_54_56_S3_S5_6 | 9 |  | Number of possible reasons listed in the outcome texts written before any outcome was known. |
| M533.w2 | T |  | 2 |  |  |
| M533.w3 | M |  | 4 |  |  |
| M533.w4 | T |  | 10 |  |  |
| M534.w1 | C | N3_54_56_S3_S5_6 | 2 |  | Number of fresh agents that checked the findings on how photos were cut. |
| M534.w2 | C | N3_54_56_S3_S5_6 | 5 |  | Number of models run on whole photos in the later run with rules fixed beforehand. |
| M534.w3 | C | N3_54_56_S3_S5_6 | 5 | M534.w2 | Number of models in the further run with fewer image tokens (the same five). |
| M535.1 | T |  | 5 |  | Tables 1 and 3 to 5 were known. The rules of both were fixed before photos were opened for them; for |
| M535.2 | R | N3_54_56_S3_S5_6 | 10.0 |  | Gain in size error (%) of the average of five models of section 5.1 over MoGe-2 with the true (known) camera on the seven benchmarks, the S2 value said to rest on DIODE. |
| M535.w1 | T |  | 2 |  |  |
| M538.w1 | C | N3_54_56_S3_S5_6 | 3 |  | Number of wrong statements corrected after the late audits by other agents. |
| M542.w1 | T |  | 5 |  |  |
| M546.3 | R | N3_54_56_S3_S5_6 | 6.1 [.1, 11.8] |  | Gain in size error (%) of MetricAnything over MoGe-2 plus the constant .0407, published runs, unknown camera, cut photos, the benchmarks without KITTI (six sets, places and sets equal), 95% interval o |
| M546.4 | R | N3_54_56_S3_S5_6 | 10.7 [.2, 19.7] |  | Same as M546.3 for the largest Depth Pro 2: gain over MoGe-2 plus .0407 without KITTI, [.2, 19.7], on the edge (fewer than 19 of 20 seeds give the verdict). |
| M546.7 | R | N3_54_56_S3_S5_6 | 7.1 [1.3, 12.3] |  | Gain in size error (%) of the trained size network (mean /e/ over three seeds) over MoGe-2 plus the constant .0407, seven benchmarks without HAMMER, unknown camera, 95% interval over places [1.3, 12.3 |
| M546.8 | R | N3_54_56_S3_S5_6 | 6.7 [.7, 12.1] |  | Same as M546.7 but over MoGe-2 plus the second constant .0469: without HAMMER, [.7, 12.1]. |
| M546.9 | R | N3_54_56_S3_S5_6 | −1.2 [−7.0, 3.8] |  | Gain of the trained size network over MoGe-2 plus .0407 on the benchmarks without KITTI, unknown camera, interval over places [−7.0, 3.8]. |
| M546.w1 | T |  | 5 |  |  |
| M546.w2 | M |  | 2 |  |  |
| M548.1 | R | N3_54_56_S3_S5_6 | −1.2 [−8.5, 5.5] |  | Gain (%) of MetricAnything over MoGe-2 plus the constant .0407, unknown camera, cut photos, benchmarks without DDAD and KITTI (five sets equal), interval over places [−8.5, 5.5]. |
| M548.2 | R | N3_54_56_S3_S5_6 | −3.0 [−9.6, 2.8] |  | Same as M548.1 on whole (uncut) photos: −3.0 [−9.6, 2.8]. |
| M550.1 | M |  | 5 |  | To find a gain of 5% in about 80% of tests (paired, two-sided at the 5% level, the gain as a share o |
| M550.2 | M |  | 80 |  | n of 5% in about 80% of tests (paired, two-sided at the 5% level, the gain as a share of the error o |
| M550.3 | M |  | 5 |  | , two-sided at the 5% level, the gain as a share of the error of our average of four) takes about 71 |
| M550.6 | M |  | .15 |  | ssume spreads of .15 to .40 of that error between places, and 300 to 2,983 with the spreads measured |
| M550.7 | M |  | .40 |  | preads of .15 to .40 of that error between places, and 300 to 2,983 with the spreads measured on the |
| M550.w1 | M |  | 4 |  |  |
| M550.w2 | M |  | 2 |  |  |
| M552.1 | T |  | 4.0 |  | nder CC BY-NC-SA 4.0, UniDepthV2 is under CC BY-NC 4.0, and UniK3D is under one of the two: its lice |
| M552.2 | T |  | 4.0 |  | s under CC BY-NC 4.0, and UniK3D is under one of the two: its licence file and its readme differ. Mo |
| M552.w1 | L |  | 1 |  |  |
| M552.w2 | T |  | 2 |  |  |
| M552.w3 | T |  | 2 |  |  |
| M552.w4 | T |  | 4 |  |  |
| M554.1 | T |  | 1 |  | th from photos.** (1) Training one small image classifier in groups of its parts, to save time, fail |
| M554.6 | M |  | .3 |  | acy within .3 points of ordinary training. Ordinary training held it in 14 of 50 runs, with a smalle |
| M554.9 | T |  | 2 |  |  leading neurons. (2) A test meant to tell missing from misread was not built, because on paper no o |
| M554.w1 | T |  | 2 |  |  |
| M554.w2 | T |  | 1 |  |  |
| M554.w3 | M |  | 1 |  |  |
| M558.1 | L |  | 886.81 |  | gth of 886.81 pixels in width and 927.06 in height, for photos of 1,024 by 768 pixels.        That t |
| M558.2 | L |  | 927.06 |  |  in width and 927.06 in height, for photos of 1,024 by 768 pixels.        That this does not fit the |
| M558.3 | L |  | 1,024 |  | for photos of 1,024 by 768 pixels.        That this does not fit the photos is known. An author of M |
| M558.4 | L |  | 768 |  |  1,024 by 768 pixels.        That this does not fit the photos is known. An author of MoGe-2, our ba |
| M558.5 | L |  | 1,321 |  | ps gives about 1,321. The data card of the MoGe benchmark says that it uses a corrected angle of vie |
| M560.2 | M |  | 20 |  |  that are 20 degrees apart; 607 were usable, from all 20 scans in 6 scenes. The other 68, all indoor |
| M560.7 | M |  | 5 |  | ength lies within 5% of 1,321, in none within 5% of the camera file. The photos give about 1,336 pix |
| M560.8 | M |  | 1,321, | M558.5 | within 5% of 1,321, in none within 5% of the camera file. The photos give about 1,336 pixels in widt |
| M560.9 | M |  | 5 | M560.7 | 1, in none within 5% of the camera file. The photos give about 1,336 pixels in width and 1,321 in he |
| M560.w1 | R | N4_S6_S7 | 0 |  | Number of usable DIODE photo pairs (of 607) whose best-fit focal length lies within 5% of the camera file's value. |
| M562.1 | M |  | 1,321 | M558.5 | is paper used 1,321 for both directions. Those of [1] did too if they were made with its published c |
| M562.2 | C | N4_S6_S7 | 1,321 |  | Focal length in pixels read in the DIODE camera files of the MoGe benchmark package. |
| M562.5 | M |  | 0 |  |  the effect, from 0 to 1, for every model, the same on all photos of DIODE. Then no verdict on the 1 |
| M562.6 | M |  | 1, |  | ffect, from 0 to 1, for every model, the same on all photos of DIODE. Then no verdict on the 18 runs |
| M562.12 | M |  | 10,000 |  |  ten runs of 10,000 draws put together, but −.05 to .96% in single runs. So it is on the edge. Our f |
| M562.w1 | T |  | 2 |  |  |
| M562.w2 | C | N4_S6_S7 | 2 |  | Number of ways of measuring by which the 1,321 width focal length is found 1.1 to 1.2% too short. |
| M562.w3 | T |  | 5 |  |  |
| M562.w4 | A | N4_S6_S7 | 4 |  | Number of models other than MoGe-2 in the average of five (5 - 1). |
| M562.w5 | M |  | .25 |  |  |
| M562.w6 | M |  | 10 |  |  |
| M564.1 | T |  | 0 |  | . On a scale from 0 (axis) to 1 (ray), pairs of photos from one spot give .0007 [.0005, .0009] for t |
| M564.2 | T |  | 1 |  |  from 0 (axis) to 1 (ray), pairs of photos from one spot give .0007 [.0005, .0009] for the makers' o |
| M564.3 | R | N4_S6_S7 | .0007 [.0005, .0009] |  | DIODE depth convention estimate on a scale 0 (along camera axis) to 1 (along pixel ray), fitted from pairs of photos from one spot, using the makers' own files (indoor): .0007 with interval [.0005, .0 |
| M564.4 | R | N4_S6_S7 | .0008 [.0006, .0009] |  | Same axis-to-ray estimate on the MoGe benchmark's copy of the same DIODE photos: .0008 [.0006, .0009]. |
| M564.5 | R | N4_S6_S7 | 1,336 |  | Focal length in pixels, width direction, fitted from turn-only pairs of DIODE photos in the makers' own files (X31/X31b). |
| M564.6 | R | N4_S6_S7 | 1,320 |  | Focal length in pixels, height direction, fitted from the makers' own files: lower end of the range 1,320 to 1,321. |
| M564.7 | R | N4_S6_S7 | 1,321 |  | Focal length in pixels, height direction, from the makers' own files: upper end of the range 1,320 to 1,321. |
| M564.8 | R | N4_S6_S7 | 7.8 |  | Middle (median) over indoor DIODE photos of the percentage of valid depth pixels of the makers' files that the MoGe benchmark copy leaves out near edges. |
| M564.9 | R | N4_S6_S7 | 38 |  | Same median percentage of left-out valid pixels over outdoor DIODE photos. |
| M564.10 | R | N4_S6_S7 | 2 |  | Minimum over outdoor DIODE photos of the percentage of valid pixels left out by the copy. |
| M564.11 | R | N4_S6_S7 | 94 |  | Maximum over outdoor DIODE photos of the percentage of valid pixels left out by the copy. |
| M566.1 | R | N4_S6_S7 | 60.8 |  | Camera score (UniK3D's rho_A, as in its released code) that a camera with the focal length measured by the project gets against the makers' camera file, on the 325 indoor DIODE photos with the makers' |
| M566.2 | C | N4_S6_S7 | 325 |  | Number of indoor DIODE photos scored (indoor validation set). |
| M566.3 | T |  | 22 |  | parison of [14] (its table 22; 70.2 to 96.1). This does not touch the size errors of this paper. [E] |
| M566.4 | L |  | 70.2 |  | parison of [14] (its table 22; 70.2 to 96.1). This does not touch the size errors of this paper. [E] |
| M566.5 | L |  | 96.1 |  | parison of [14] (its table 22; 70.2 to 96.1). This does not touch the size errors of this paper. [E] |
| M568.1 | C | N4_S6_S7 | 191 |  | Number of photos of four benchmarks with older uncut-photo runs (S8). |
| M568.2 | R | N4_S6_S7 | −3.9 |  | Gain (%) of FoundationGeo-1.1 over MoGe-2 plus the constant .0407 on whole photos, unknown camera, seven sets (DIODE keeps published errors): −3.9 (Table S7); it changes sign without DIODE. |
| M568.3 | R | N4_S6_S7 | .7 |  | Gain (%) of FoundationGeo-1.1 over MoGe-2 plus .0407 on whole photos, unknown camera, without DIODE: .7. |
| M568.w1 | T |  | 5 |  |  |
| M568.w2 | A | N4_S6_S7 | 6 |  | Number of benchmarks left after removing DIODE from the seven. |
| M568.w3 | T |  | 7 |  |  |
| M570.1 | C | N4_S6_S7 | 191 | M568.1 | Number of photos of the S8 same-photos comparison (40 NYUv2, 40 KITTI, 31 ETH3D, 80 DIODE). |
| M570.2 | R | N4_S6_S7 | 6.6 [−.4, 12.8] |  | Gain (%) of MoGe-2 plus .0407 over MoGe-2 on the 111 photos (NYUv2, KITTI, ETH3D of the 191), cut (published) runs, unknown camera, sets equal: 6.6 [−.4, 12.8], interval over places. |
| M570.3 | R | N4_S6_S7 | 23.8 [5.2, 39.2] |  | Gain (%) of FoundationGeo-1.1 over MoGe-2 plus .0407, same photos without DIODE, cut, unknown camera: 23.8 [5.2, 39.2]. |
| M570.4 | R | N4_S6_S7 | 14.9 [.6, 27.3] |  | Gain (%) of MetricAnything over MoGe-2 plus .0407, same photos without DIODE, cut, unknown camera: 14.9 [.6, 27.3]. |
| M570.5 | T |  | 0 |  |  [.6, 27.3], above 0 in 76 of 101 runs of draws). On the uncut photos the average of three models is |
| M570.6 | R | N4_S6_S7 | 76 |  | Number of 101 bootstrap seed runs in which the lower end of the M570.4 interval is above 0. |
| M570.7 | M |  | 101 |  | bove 0 in 76 of 101 runs of draws). On the uncut photos the average of three models is ahead of Metr |
| M570.8 | R | N4_S6_S7 | 21.3 [9.0, 31.7] |  | Gain (%) of the average (signed errors) of MetricAnything, FoundationGeo-1.1 and UniDepthV2-L over MetricAnything, uncut photos (our older runs; score ln of ratio of medians), 191 photos without DIODE |
| M570.9 | R | N4_S6_S7 | −17.6 [−46.0, 4.8] |  | Gain (%) of FoundationGeo-1.1 over MoGe-2 plus .0407, uncut photos, without DIODE, unknown camera: −17.6 [−46.0, 4.8]. |
| M570.w1 | R | N4_S6_S7 | 5 |  | Number of verdicts (Table S6 and the text below it: ahead / behind / not shown) that change when DIODE is left out of the 191-photo comparison, unknown camera, cut and uncut. |
| M570.w2 | M |  | 3 |  |  |
| M570.w3 | R | N4_S6_S7 | 3 |  | Number of further gains in and below Table S6 that change sign without DIODE and are shown neither with nor without it. |
| M574.1 | T |  | 5 |  | Tables 1 and 3 to 5 were known, we drew the measured depth onto 80 photos of the ten sets of Table 4 |
| M574.5 | M |  | 5.5 |  | things more, by 5.5 to 15.4 pixels (size 1) or by twice that. Faults to the side matter less: at siz |
| M574.6 | M |  | 15.4 |  | y 5.5 to 15.4 pixels (size 1) or by twice that. Faults to the side matter less: at size 1 they would |
| M574.7 | T |  | 1 |  |  15.4 pixels (size 1) or by twice that. Faults to the side matter less: at size 1 they would give le |
| M574.8 | T |  | 1 |  | ter less: at size 1 they would give less than .07 of the place part on every set. Two readers judged |
| M574.10 | M |  | 2 |  | by more than about 2 to 3.5 pixels in at least two places, to one side or all outward or inward from |
| M574.11 | M |  | 3.5 |  | bout 2 to 3.5 pixels in at least two places, to one side or all outward or inward from the middle, o |
| M574.w1 | T |  | 10 |  |  |
| M574.w2 | M |  | 1 |  |  |
| M574.w3 | M |  | 2 |  |  |
| M574.w4 | M |  | 2 |  |  |
| M574.w5 | T |  | 1 |  |  |
| M574.w6 | M |  | 5 |  |  |
| M574.w7 | M |  | 1 |  |  |
| M576.3 | T |  | 1 |  | f 9 faults of size 1 on DDAD. On RELLIS-3D the agent who built the check had found none of 3 planted |
| M576.w1 | C | N4_S6_S7 | 0 |  | Number of 3 planted faults on RELLIS-3D that the agent who built the check found in the trial readings. |
| M578.1 | T |  | 1 |  | ed faults of size 1 and two of double size, read by two readers, make four readings for each size. A |
| M578.2 | M |  | 45 |  | e, within 45 degrees. "Fits" and "does not fit" both need proof from each reader: at least two of th |
| M578.3 | M |  | 3 |  | "Fits" also needs 3 of the 4 readings at size 1 and 5 of all 8; no photo called wrong by both reader |
| M578.4 | M |  | 4 |  | so needs 3 of the 4 readings at size 1 and 5 of all 8; no photo called wrong by both readers; and at |
| M578.5 | T |  | 1 |  |  readings at size 1 and 5 of all 8; no photo called wrong by both readers; and at least 60% of the p |
| M578.6 | M |  | 5 |  | ings at size 1 and 5 of all 8; no photo called wrong by both readers; and at least 60% of the photos |
| M578.7 | M |  | 8 |  | ize 1 and 5 of all 8; no photo called wrong by both readers; and at least 60% of the photos called r |
| M578.8 | M |  | 60 |  | rs; and at least 60% of the photos called right by both, or right by one and "cannot say" by the oth |
| M578.w1 | M |  | 2 |  |  |
| M578.w2 | M |  | 4 |  |  |
| M578.w3 | M |  | 2 |  |  |
| M578.w4 | M |  | 8 |  |  |
| M578.w5 | M |  | 2 |  |  |
| M578.w6 | M |  | .25 |  |  |
| M580.2 | C | N4_S6_S7 | 640 |  | Width in pixels of the NYUv2 and iBims-1 photos as used in the check of measured depth drawn on photos (S7, Table S4). |
| M580.3 | C | N4_S6_S7 | 750 |  | Width in pixels of the KITTI photos as used in the S7 overlay check. |
| M580.4 | C | N4_S6_S7 | 1,022 |  | Smallest width in pixels of the photos, as used in the S7 overlay check, among the sets other than NYUv2, iBims-1 and KITTI (DIODE, DDAD, RELLIS-3D, ETH3D, HAMMER, ZEDD, FIORD). |
| M580.5 | C | N4_S6_S7 | 1,024 |  | Largest width in pixels of the photos, as used in the S7 overlay check, among the sets other than NYUv2, iBims-1 and KITTI. |
| M580.6 | T |  | 1 |  |  1,024 wide. Size 1 is given for faults that move all points alike; where near things move more, the |
| M580.7 | C | N4_S6_S7 | 8.9 |  | S7 planted faults of size 1 in which near things move more (KITTI): shift in pixels of the nearest quarter of the depth, at the photo width used. |
| M580.8 | C | N4_S6_S7 | 7.3 |  | Same as M580.7 for DDAD: shift in pixels of the nearest quarter, size-1 planted fault where near things move more. |
| M580.9 | C | N4_S6_S7 | 12.5 |  | Same as M580.7 for RELLIS-3D: shift in pixels of the nearest quarter, size-1 planted fault where near things move more. |
| M580.10 | M |  | 24 |  | 4; worked out on 24 other photos per set, with moves of 1, 2, 4, 8, 16, 32, 64 and 96 pixels and a s |
| M580.11 | M |  | 1, |  | t, with moves of 1, 2, 4, 8, 16, 32, 64 and 96 pixels and a straight line in log pixels and log scat |
| M580.12 | M |  | 2, |  | with moves of 1, 2, 4, 8, 16, 32, 64 and 96 pixels and a straight line in log pixels and log scatter |
| M580.13 | M |  | 4, |  | h moves of 1, 2, 4, 8, 16, 32, 64 and 96 pixels and a straight line in log pixels and log scatter be |
| M580.14 | M |  | 8, |  | oves of 1, 2, 4, 8, 16, 32, 64 and 96 pixels and a straight line in log pixels and log scatter betwe |
| M580.15 | M |  | 16, |  |  of 1, 2, 4, 8, 16, 32, 64 and 96 pixels and a straight line in log pixels and log scatter between t |
| M580.16 | M |  | 32, |  | 1, 2, 4, 8, 16, 32, 64 and 96 pixels and a straight line in log pixels and log scatter between them. |
| M580.17 | M |  | 64 |  | 2, 4, 8, 16, 32, 64 and 96 pixels and a straight line in log pixels and log scatter between them. On |
| M580.18 | M |  | 96 |  | 32, 64 and 96 pixels and a straight line in log pixels and log scatter between them. On the sets mar |
| M580.19 | R | N4_S6_S7 | 21 |  | Over the Table 4 sets marked with a dagger (truth scatter larger than an error unrelated to the models can be): lowest share, in %, of redraws of the places in which the truth scatter is NOT larger th |
| M580.20 | R | N4_S6_S7 | 30 |  | Highest share, in %, over the dagger sets of Table 4, of redraws of the places in which the truth scatter is not larger than the largest error unrelated to the models can be (companion of M580.19). |
| M580.w1 | C | N4_S6_S7 | 10 |  | Number of data sets on whose photos the measured depth was drawn in the S7 check (Table S4). |
| M580.w2 | M |  | 2 |  |  |
| M580.w3 | M |  | 2 |  |  |
| M580.w4 | M |  | 0.25 |  |  |
| M584.8 | M |  | 9.6 |  | 9.6 |
| M585.8 | M |  | 9.6 | M584.8 | 9.6 |
| M586.8 | M |  | 15.4 |  | 15.4 |
| M587.8 | M |  | 5.9 |  | 5.9 |
| M588.8 | M |  | 5.5 |  | 5.5 |
| M589.8 | M |  | 8.5 |  | 8.5 |
| M590.8 | M |  | 15.4 | M586.8 | 15.4 |
| M591.8 | M |  | 15.3 |  | 15.3 |
| M592.8 | M |  | 15.4 | M586.8 | 15.4 |
| M593.8 | M |  | 15.4 | M586.8 | 15.4 |
| M596.9 | M |  | .25 |  | ace part, where .25 is the border). On FIORD both did so in one of the four photos without a planted |
| M596.w1 | R | N4_S6_S7 | 7 |  | Number of the ten S7 sets with outcome 'cannot be judged' under the pre-set rule applied to both readers' answers. |
| M596.w2 | R | N4_S6_S7 | 2 |  | RELLIS-3D, among the 3 of 13 unplanted photos where both readers saw the depth beside the things: number with a shift of about 6 and 7 pixels left or up-left. |
| M596.w3 | R | N4_S6_S7 | 1 |  | RELLIS-3D: number of those 3 photos with a shift of about 19 pixels down. |
| M596.w4 | M |  | 1 |  |  |
| M596.w5 | R | N4_S6_S7 | 1 |  | FIORD: number of the photos without a planted fault on which both readers saw the depth beside the things (shift about 5 pixels left). |
| M596.w6 | C | N4_S6_S7 | 4 |  | Number of FIORD photos without a planted fault in the S7 check. |
| M596.w7 | T |  | 2 |  |  |
| M598.w1 | C | N4_S6_S7 | 0 |  | Number of planted faults in S7 that imitate a wrong distance or a camera placed wrongly along the viewing direction (none planted). |
| M600.2 | M |  | 13 |  | 4% of cases with 13 photos and 70% with 5; a set of 5 photos with a quarter of its places off by dou |
| M600.4 | M |  | 5 |  | hotos and 70% with 5; a set of 5 photos with a quarter of its places off by double size still got it |
| M600.5 | M |  | 5 | M600.4 |  with 5; a set of 5 photos with a quarter of its places off by double size still got it in 20%. So " |
| M600.w1 | M |  | 4 |  |  |
| M600.w2 | T |  | 1 |  |  |
| M600.w3 | T |  | 2 |  |  |
| M600.w4 | M |  | 0.25 |  |  |
| M602.12 | R | N4_S6_S7 | 4.8 |  | NYUv2: size in pixels of a uniform upward move of the depth at which the S7 rule would no longer give 'fits' (from the fitted line of log scatter against log pixels and the .25 share border). |
| M604.w1 | C | N4_S6_S7 | 1 |  | Number of agents that lost part of its memory while judging a RELLIS-3D photo in S7. |
| M604.w2 | R | N4_S6_S7 | 10 |  | Number of the ten S7 sets whose outcome is unchanged when both slipped answers are recoded as 'cannot say' (all ten). |
| M604.w3 | C | N4_S6_S7 | 4 |  | Number of S7 drawings for which agents made brightened cut-outs. |
| M610.w1 | T |  | 10 |  |  |
| M617.1 | M |  | 70 |  | e views of 70 degrees that we had first cut from fisheye photos with their calibration. In our older |
| M617.4 | L |  | 2,048, |  | the benchmark sets 2,048, 1,400 and 1,664, and so did our last run ("Five models on whole photos").* |
| M617.5 | L |  | 1,400 |  | the benchmark sets 2,048, 1,400 and 1,664, and so did our last run ("Five models on whole photos").* |
| M617.6 | L |  | 1,664, |  | the benchmark sets 2,048, 1,400 and 1,664, and so did our last run ("Five models on whole photos").* |
| M620.w1 | T |  | 1 |  |  |
| M622.1 | R | N5_S8 | .0006 |  | Largest absolute difference, over the five models of section 3.2, two camera settings (unknown, true) and the benchmarks run, between our error on cut photos (middle photo, i.e. median of e) and the p |
| M622.w1 | C | N5_S8 | 3 |  | Number of sets on which our older MoGe-2 runs on cut photos used smaller photos than the benchmark (ETH3D, DDAD, HAMMER), where agreement is only within .014. |
| M624.w1 | M |  | 4 |  |  |
| M624.w2 | C | N5_S8 | 3 |  | Number of models outside the Uni line (among those run on uncut TUM-Ref) for which the mask was also changed between uncut and cut runs. |
| M624.w3 | M |  | 4 |  |  |
| M624.w4 | C | N5_S8 | 1 |  | Number of rooms/offices that TUM-Ref covers. |
| M626.6 | M |  | 384 |  | rter side 384 pixels, about half the image tokens inside MoGe-2), in the masks (each model's own) an |
| M626.w1 | C | N5_S8 | 4 |  | Number of benchmarks with older own runs on uncut photos (NYUv2, KITTI, ETH3D, DIODE; 191 photos). |
| M632.1 | M |  | .0407 |  | MoGe-2 plus the constant .0407 |
| M639.7 | T |  | 0 |  | terval lies below 0 in 6 of 20 seeds; −4.2% [−26.5, 13.9]; −6.6% [−19.3, 3.3]). In neither way is on |
| M639.8 | R | N5_S8 | 6 |  | Gain in size error over MoGe-2 (true camera, uncut own photos, NYUv2 only, MoGe-2 plus constant .0407): number of 20 random seeds of the redraws in which the 95% interval lies wholly below 0. |
| M639.9 | M |  | 20 |  |  below 0 in 6 of 20 seeds; −4.2% [−26.5, 13.9]; −6.6% [−19.3, 3.3]). In neither way is one of the th |
| M639.w1 | R | N5_S8 | 0 |  | Number of the three per-set losses of the constant (NYUv2, ETH3D, DIODE; true camera, uncut photos) whose interval excludes 0. |
| M641.w1 | M |  | 1 |  |  |
| M641.w2 | C | N5_S8 | 2 |  | Number of fresh agents that read rules and programs of the KITTI feeding-steps test (X17) before the run. |
| M641.w3 | T |  | 2 |  |  |
| M643.3 | M |  | 1,800 |  |  the turn, at 1,800 and at 3,600 tokens; all measured points, drives counted equally). This is .87 [ |
| M643.4 | M |  | 3,600 |  |  1,800 and at 3,600 tokens; all measured points, drives counted equally). This is .87 [.75, 1.03] of |
| M643.9 | M |  | 3,600 | M643.4 | artly cancel: 3,600 instead of 1,800 tokens give −.028 and −.012 (whole photo, no turn), the turn +. |
| M643.10 | M |  | 1,800 | M643.3 | 00 instead of 1,800 tokens give −.028 and −.012 (whole photo, no turn), the turn +.016 and −.002 (cu |
| M643.15 | M |  | 3,600 | M643.4 | 2 (cut photo, 3,600 tokens). The error of all 40 photos moves in these directions (counted afterward |
| M643.w1 | M |  | 4 |  |  |
| M645.1 | M |  | 3,600 | M643.4 | e true camera, 3,600 tokens, no turn and the score of section 3.1, the constant helps on these whole |
| M645.15 | M |  | 8 |  | 162, .195] under 8 m and by −.009 [−.022, .004] beyond 30 m. The depth of the cut photos is not righ |
| M645.17 | M |  | 30 |  | 2, .004] beyond 30 m. The depth of the cut photos is not right then either: points under 8 m come ou |
| M645.18 | M |  | 8 | M645.15 | er: points under 8 m come out too far (+.106), those beyond 30 m too near (−.118), and in the median |
| M645.20 | M |  | 30 | M645.17 | 6), those beyond 30 m too near (−.118), and in the median this cancels. For points from 0 to 8 and 8 |
| M645.22 | T |  | 0 |  | . For points from 0 to 8 and 8 to 12 m, about half of all, the constant does harm on most photos; fo |
| M645.23 | M |  | 8 | M645.15 |  points from 0 to 8 and 8 to 12 m, about half of all, the constant does harm on most photos; for tho |
| M645.24 | M |  | 8 | M645.15 | s from 0 to 8 and 8 to 12 m, about half of all, the constant does harm on most photos; for those fro |
| M645.27 | M |  | 30 | M645.17 | l, the constant does harm on most photos; for those from 18 to 30 m and beyond it helps on most. [E] |
| M647.1 | M |  | 60 |  |  only the middle 60% of the height) does not settle it: on the same points its error lies −.132 [−.1 |
| M647.w1 | C | N5_S8 | 1 |  | Number of models in the KITTI feeding-steps test (MoGe-2 with normals). |
| M647.w2 | C | N5_S8 | 1 |  | Number of cars that took the 40 KITTI photos of the feeding test. |
| M647.w3 | C | N5_S8 | 1 |  | Number of recording days from which 31 of the 40 KITTI photos come (one). |
| M651.10 | C | N5_S8 | 156 |  | Number of whole photos repeated by the second program (X24 audit of the five-model whole-photo run). |
| M651.11 | R | N5_S8 | 58 |  | X24: number of the 60 cells (set x model x camera setting) on which the second program on another GPU agrees with the first run within the limits fixed before, on the 156 repeated whole photos. |
| M651.12 | C | N5_S8 | 60 |  | Number of cells (set x model x camera) compared in the X24 repeat (6 sets x 5 models x 2 cameras). |
| M651.13 | C | N5_S8 | 70 |  | Denominator of the HAMMER disagreement: number of HAMMER photos in the cell of the X24 repeat where one photo differs (UniK3D-L, true camera). |
| M651.w1 | R | N5_S8 | 2 |  | X24: number of the 60 cells that do not agree within the limits (both UniK3D-L with true camera, KITTI and HAMMER). |
| M651.w2 | R | N5_S8 | 0.5 |  | KITTI, X24: offset in pixels of the principal point (middle of the lens) used by the second program relative to the first. |
| M651.w3 | R | N5_S8 | 1 |  | X24: number of HAMMER photos that differ in the disagreeing cell (UniK3D-L, true camera). |
| M653.1 | M |  | 20 |  | photos.* On every 20th photo (179) we also ran the loader's cut photo. There our runs give the publi |
| M653.w1 | T |  | 5 |  |  |
| M655.1 | C | N5_S8 | 14 |  | Number of the 18 other published runs of section 5.5 that were not run on whole photos. |
| M655.w1 | T |  | 4 |  |  |
| M675.w1 | C | N5_S8 | 2 |  | Number of sets in which the camera axis lies far from the middle of the stored photo (DDAD, iBims-1), left out in one count. |
| M675.w2 | R | N5_S8 | 0 |  | Whole photos, true camera, without DDAD and iBims-1: number of the four models (MetricAnything, UniK3D-L, FoundationGeo-1.1, UniDepthV2-L) shown ahead of MoGe-2 (gain in size error, interval over plac |
| M677.4 | T |  | 0 |  | rvals that include 0. With unknown camera the equal averages of the constant, 7.9 and 7.8%, hide two |
| M677.w1 | T |  | 2 |  |  |
| M677.w2 | R | N5_S8 | 5 |  | NYUv2, unknown camera: number of the five models that put the stored (whole) photo nearer than the loader's cut photo (all five, by .018 to .033 in e). |
| M679.5 | R | N5_S8 | 4.8 [−2.1, 11.6] |  | Whole photos, unknown camera: gain in size error, %, of MetricAnything over plain MoGe-2 with both DDAD and KITTI left out (places equal within set, sets equal), with 95% interval over places [-2.1, 1 |
| M679.11 | M |  | .0407 | M632.1 |  not come from .0407 having been fitted on cut photos: constants fitted on whole photos of the other |
| M679.16 | M |  | .0407 | M632.1 | se constants, .0407 too, were fitted without the camera. On whole photos the harm grows with the con |
| M679.18 | M |  | .02 |  | .7% [.3, 3.1] at .02, 14.6% [10.4, 19.4] at .06. We say "fed" and not "cut" because the number of pi |
| M679.20 | M |  | .06 |  | % [10.4, 19.4] at .06. We say "fed" and not "cut" because the number of pixels changes too: on KITTI |
| M679.w1 | M |  | 1 |  |  |
| M681.w1 | C | N5_S8 | 7 |  | Number of places of HAMMER (scenes), used in the exact redraws. |
| M681.w2 | M |  | 4 |  |  |
| M681.w3 | M |  | 5 |  |  |
| M683.3 | R | N5_S8 | 24 |  | HAMMER, true camera, cut photos: number of the 25 published runs (MoGe-2, the 18 of section 5.5, six runs of four further models) whose size error is positive (too far). |
| M683.5 | R | N5_S8 | −.144 |  | HAMMER, true camera: size error (ln, negative = too near) of MetricAnything's depth-map model from its published run, averaged over the seven scenes. |
| M683.9 | M |  | 5 |  | f the file within 5%. On HAMMER 342 of 1,463 pairs were usable, from all 7 scenes; 89% of them lie w |
| M683.14 | M |  | 5 | M683.9 | of them lie within 5% of the file, and the middle pair of every scene within 2%. So the focal length |
| M683.16 | M |  | 5 | M683.9 | e is right within 5% by our rule, and within about 2% by the middle pairs. This is far less than the |
| M683.w1 | R | N5_S8 | 7 |  | HAMMER: number of the seven scenes in which MetricAnything's depth-map model (true camera) comes out too near (all seven). |
| M683.w2 | M |  | 2 |  |  |
| M683.w3 | C | N5_S8 | 1 |  | Number of program errors repaired after 582 pairs in the focal length check, with full rerun. |
| M685.1 | R | N5_S8 | 17 |  | HAMMER depth test (X28): smallest number of usable photo pairs of the table among the three scenes that had too few. |
| M685.2 | R | N5_S8 | 19, |  | X28: largest number of usable table pairs among those three scenes. |
| M685.3 | M |  | 20 |  | (17 to 19, where 20 were needed). What was measured agrees with the depth: the movement of the robot |
| M685.4 | R | N5_S8 | 3 |  | X28: largest deviation, %, over all scenes, between camera movement from the photos with the makers' depth and the movement of the robot arm carrying the camera (photos with objects only). |
| M685.5 | R | N5_S8 | 1.4 |  | X28: largest deviation, %, between a depth sensor and the makers' depth in the two scenes where the models are farthest off (also on empty-table photos). |
| M685.6 | R | N5_S8 | +.69 |  | HAMMER, the first of the two farthest-off scenes: size error e (ln, positive = too far) of the models on photos of the empty table. |
| M685.7 | R | N5_S8 | +.07 |  | Same scene and models: size error on photos with objects on the table, taken from the same places. |
| M685.8 | R | N5_S8 | +.51 |  | HAMMER, the other farthest-off scene: size error of the models on the empty table. |
| M685.9 | R | N5_S8 | +.31 |  | Same scene as M685.8: size error with objects on the table. |
| M685.10 | R | N5_S8 | .149 [.020, .182] |  | HAMMER: truth scatter between places (ln units) that would alone give the whole place part of the two lines (Table 4, unknown camera, cut photos), with 95% interval over the seven scenes (exact redraw |
| M685.w1 | R | N5_S8 | 3 |  | X28: number of HAMMER scenes with too few usable pairs of table photos, so the test could not decide. |
| M685.w2 | C | N5_S8 | 2 |  | Number of scenes (those where the models are farthest off) in which the depth sensor was compared with the makers' depth. |
| M685.w3 | T |  | 1 |  |  |
| M687.1 | M |  | 1,200 |  | ain with about 1,200 (the Uni models at their lowest level), on whole and on cut photos of all seven |
| M687.2 | T |  | 18 |  |  counts over the 18 runs are not made again. Of 17 verdicts 3 change on whole and 3 on cut photos, a |
| M687.3 | C | N5_S8 | 17 |  | Number of verdicts (shown ahead / not shown / shown behind) compared between most tokens and about 1,200 tokens, for each of whole and cut photos (seven sets). |
| M687.4 | R | N5_S8 | 3 |  | Fewer-tokens run (about 1,200 tokens, same five models, seven sets with DIODE keeping what rule applies): number of the 17 verdicts that change on whole photos, all to 'not shown'. |
| M687.5 | R | N5_S8 | 3 |  | Same, number of the 17 verdicts that change on cut photos. |
| M687.6 | C | N5_S8 | 6 |  | Number of DIODE scenes used as places in the sensitivity count (instead of 20 scans). |
| M687.7 | R | N5_S8 | 7.7 [2.9, 12.4] |  | Whole photos, unknown camera, most tokens: gain in size error, %, of MetricAnything over MoGe-2 plus .0407, seven sets, places and sets equal, with interval [2.9, 12.4]. |
| M687.8 | R | N5_S8 | 2.0 [−3.9, 7.4] |  | Same comparison at about 1,200 tokens (Uni models at lowest level), whole photos, unknown camera: gain % with interval [-3.9, 7.4]. |
| M687.9 | R | N5_S8 | 11.9 [1.9, 20.8] |  | Cut photos, unknown camera, most tokens (published): gain % of UniK3D-L over MoGe-2, interval [1.9, 20.8]. |
| M687.10 | R | N5_S8 | 7.7 [−1.6, 15.8] |  | Cut photos, unknown camera, about 1,200 tokens: gain % of UniK3D-L over MoGe-2, interval [-1.6, 15.8]. |
| M687.11 | R | N5_S8 | −15.0 [−31.3, −2.4] |  | Cut photos, true camera, most tokens (published): gain % of FoundationGeo-1.1 over MoGe-2, interval [-31.3, -2.4]. |
| M687.12 | R | N5_S8 | −8.7 [−23.0, 2.8] |  | Cut photos, true camera, about 1,200 tokens: gain % of FoundationGeo-1.1 over MoGe-2, interval [-23.0, 2.8]. |
| M687.13 | R | N5_S8 | 5 |  | Fewer-tokens comparison counted without DIODE: number of verdicts that change on whole photos. |
| M687.14 | R | N5_S8 | 4 |  | Fewer-tokens comparison without DIODE: number of verdicts that change on cut photos. |
| M687.w1 | T |  | 5 |  |  |
| M687.w2 | T |  | 7 |  |  |
| M687.w3 | R | N5_S8 | 0 |  | Fewer-tokens run: number of verdicts (whole or cut) that reverse from ahead to behind or back. |
| M687.w4 | R | N5_S8 | 5 |  | Of the six changed verdicts (3 whole + 3 cut), number in which the change of the gain (fewer minus most tokens, same redraws) is shown. |
| M687.w5 | A | N5_S8 | 6 |  | Total changed verdicts: 3 on whole plus 3 on cut photos. |
| M687.w6 | R | N5_S8 | 3 |  | Number of the six changed verdicts that are firm: the word also changes with 6 DIODE scenes as places and does not hang on the random draws. |
| M689.1 | R | N5_S8 | 7.5 [1.1, 13.5] |  | About 1,200 image tokens (Uni models at lowest level), whole photos, unknown camera, seven benchmarks, places and sets equal: gain (% cut in mean /e/) of MetricAnything over plain MoGe-2, with 95% int |
| M689.2 | R | N5_S8 | 15.0 [8.4, 21.4] |  | About 1,200 tokens, cut photos, unknown camera, seven benchmarks: gain % of MetricAnything over plain MoGe-2, 95% interval [8.4, 21.4] over places. |
| M689.3 | R | N5_S8 | 6.8 [4.1, 9.8] |  | About 1,200 tokens, whole photos, true camera, seven benchmarks: harm of the constant (.0407 ln units added to MoGe-2), printed as positive % increase in mean /e/ over MoGe-2, 95% interval [4.1, 9.8]  |
| M689.4 | R | N5_S8 | 15.5 [11.9, 20.0] |  | As M689.3 on cut photos (true camera, about 1,200 tokens): harm of the constant in %, interval [11.9, 20.0]. |
| M689.5 | R | N5_S8 | .126 |  | MoGe-2 size error (mean /e/ in ln, places and seven sets equal), about 1,200 tokens, whole photos, unknown camera. |
| M689.6 | R | N5_S8 | .132 |  | MoGe-2 size error (mean /e/, ln), most tokens (3,600), whole photos, unknown camera, seven sets, places and sets equal. |
| M689.w1 | R | N5_S8 | 0 |  | Number of models (of MetricAnything, FoundationGeo-1.1, UniK3D-L, UniDepthV2-L) shown ahead of MoGe-2 (95% interval over places above 0) with the true camera at about 1,200 tokens: none. |
| M693.1 | T |  | 0 |  | an interval above 0 can still hang on one small data set, on how the photos were fed, or on chance i |
| M693.2 | C | N6_S9_text | 23 |  | Number of statements counted again in Table S8 (rows 1 to 23). |
| M693.w1 | T |  | 7 |  |  |
| M695.1 | T |  | 3 |  |  on cut photos (row 3). No single set carries it, every grouping of photos into places that we tried |
| M695.2 | T |  | 4 |  | ngs on HAMMER (row 4). Outside the table, the place part of the two lines, averaged over the seven b |
| M695.3 | T |  | 1, |  | ny one set. Rows 1, 13 and 18 are firm on these seven sets but not shown over sets: the constant hel |
| M695.4 | T |  | 13 |  |  one set. Rows 1, 13 and 18 are firm on these seven sets but not shown over sets: the constant helps |
| M695.5 | T |  | 18 |  | . Rows 1, 13 and 18 are firm on these seven sets but not shown over sets: the constant helps with un |
| M695.6 | T |  | 22 |  | n MoGe-2, and UniDepthV2-L is behind MoGe-2 plus the constant. Row 22 was not counted over sets. [E] |
| M695.w1 | R | N6_S9_text | 1 |  | Number of the 23 Table S8 statements that are firm on every count (no leave-one-set-out change, same word under the other feeding, at least 19 of 20 draw sets, shown over sets as t interval on seven p |
| M695.w2 | R | N6_S9_text | 0 |  | Row 3 (harm of constant .0407 to MoGe-2, true camera, cut photos, seven benchmarks): number of single sets whose omission changes the word: none. |
| M695.w3 | T |  | 2 |  |  |
| M695.w4 | T |  | 7 |  |  |
| M695.w5 | T |  | 7 |  |  |
| M697.1 | R | N6_S9_text | 18 |  | Number of the 23 Table S8 rows, other than rows 1, 3, 13, 18 and 22, whose word changes when some single benchmark is left out. |
| M697.2 | R | N6_S9_text | 3 |  | Number of Table S8 rows, of those countable on both cut and whole photos, whose word changes with the other feeding. |
| M697.3 | R | N6_S9_text | 13 |  | Number of Table S8 rows that could be counted on both cut and whole photos. |
| M697.4 | R | N6_S9_text | 3 |  | Number of the 23 Table S8 rows whose word is given by fewer than 19 of 20 further sets of bootstrap draws. |
| M697.5 | C | N6_S9_text | 23 | M693.2 | Total rows of Table S8. |
| M697.6 | R | N6_S9_text | 36 |  | Number of 'not shown' results that were checked for equivalence within ±5% (90% interval over places of the gain wholly inside ±5). |
| M697.7 | R | N6_S9_text | 32 |  | Of those 36 'not shown' results, number whose 90% interval is not wholly inside ±5% (a 5% difference stays open); claimed to include all of those in rows 10, 11 and 23. |
| M697.8 | M |  | 5 |  |  checked for this, 32 leave a difference of 5% open, among them all those of rows 10, 11 and 23. [E] |
| M697.9 | T |  | 10, |  |  checked for this, 32 leave a difference of 5% open, among them all those of rows 10, 11 and 23. [E] |
| M697.10 | T |  | 11 |  |  checked for this, 32 leave a difference of 5% open, among them all those of rows 10, 11 and 23. [E] |
| M697.11 | T |  | 23 |  |  checked for this, 32 leave a difference of 5% open, among them all those of rows 10, 11 and 23. [E] |
| M697.w1 | R | N6_S9_text | 9 |  | Among the 18 Table S8 rows that change when one set is left out, the number that change on omitting KITTI, and likewise on omitting HAMMER: nine each. |
| M697.w2 | T |  | 2 |  |  |
| M699.1 | C | N6_S9_text | 23 | M693.2 | Number of statements in Table S8. |
| M699.2 | M |  | 20 |  | ws": how many of 20 further sets of draws give the same word; below 19 it is on the edge, also where |
| M699.3 | M |  | 19 |  |  same word; below 19 it is on the edge, also where "edge" stands. "Over sets": the seven sets as the |
| M699.4 | M |  | 5 |  |  counted. "Within 5%" and "under 5": not shown, but the 90% interval lies wholly inside ±5 (row 4: [ |
| M699.5 | M |  | 5 |  | hin 5%" and "under 5": not shown, but the 90% interval lies wholly inside ±5 (row 4: [−4.9, 1.1]; ro |
| M699.6 | M |  | 90 |  | t shown, but the 90% interval lies wholly inside ±5 (row 4: [−4.9, 1.1]; row 20: [−4.6, −.2]; counte |
| M699.7 | M |  | 5 |  | es wholly inside ±5 (row 4: [−4.9, 1.1]; row 20: [−4.6, −.2]; counted afterwards). Image tokens as i |
| M699.8 | T |  | 4 |  | olly inside ±5 (row 4: [−4.9, 1.1]; row 20: [−4.6, −.2]; counted afterwards). Image tokens as in the |
| M699.9 | R | N6_S9_text |  [−4.9, 1.1] |  | 90% interval over places [−4.9, 1.1] for row 4 with HAMMER left out: gain % of MoGe-2 plus constant .0407 over MoGe-2, true camera, whole photos, the other six benchmarks (point −1.9). |
| M699.10 | T |  | 20 |  | ow 4: [−4.9, 1.1]; row 20: [−4.6, −.2]; counted afterwards). Image tokens as in the published runs.* |
| M699.11 | R | N6_S9_text |  [−4.6, −.2] |  | 90% interval over places [−4.6, −.2] for row 20: change (whole minus cut, percentage points) of UniK3D-L's gain over MoGe-2, unknown camera, seven benchmarks, same redrawn places. |
| M699.w1 | T |  | 7 |  |  |
| M704.1 | T |  | 1 |  | 1. Unknown camera, cut: better |
| M704.2 | R | N6_S9_text | 7.9 [5.2, 10.7] |  | Row 1: gain % (cut in mean /e/) of MoGe-2 plus constant .0407 over MoGe-2, unknown camera, cut photos (published run), seven benchmarks, places and sets equal; 95% interval [5.2, 10.7] redrawing place |
| M704.3 | R | N6_S9_text | 7.8 |  | Row 1 'Other photos': same gain (constant .0407, unknown camera) on whole photos; word the same (shown better). |
| M704.4 | R | N6_S9_text | 20 |  | Row 1 'Draws': number of 20 further sets of bootstrap draws giving the same word. |
| M704.5 | R | N6_S9_text | 5.4 [−4.8, 14.7] | M309.4 | Row 1 'Over sets': mean of the seven per-set percent gains of MoGe-2 plus .0407 over MoGe-2 (unknown camera, cut), t interval, 6 df, [−4.8, 14.7]. |
| M704.w1 | R | N6_S9_text | 0 |  | Row 1: number of single benchmarks whose omission changes the word: none. |
| M705.1 | T |  | 2 |  | 2. The same, constant from the other six sets: better |
| M705.2 | R | N6_S9_text | 4.2 [.6, 8.5] | M312.2 | Row 2: gain % over MoGe-2 of MoGe-2 plus one constant fitted on the other six benchmarks (refitted in every draw), unknown camera, cut photos, seven sets; 95% interval [.6, 8.5] over places. 'Changes  |
| M705.3 | R | N6_S9_text | 5.3 |  | Row 2 'Other photos': same gain with constant from the other six sets, on whole photos, unknown camera. |
| M705.4 | R | N6_S9_text | 20 |  | Row 2 draws (of 20) giving the same word. |
| M705.5 | R | N6_S9_text | −1.1 [−25.6, 18.6] |  | Row 2 over sets: mean of seven per-set gains (constant from other six, unknown camera, cut), t interval 6 df [−25.6, 18.6]. |
| M705.w1 | M |  | 6 |  |  |
| M706.1 | T |  | 3 |  | 3. True camera, cut: worse |
| M706.2 | R | N6_S9_text | −15.3 [−19.6, −11.7] |  | Row 3: gain % of MoGe-2 plus .0407 over MoGe-2, true camera, cut photos, seven benchmarks (negative = worse); 95% interval [−19.6, −11.7] over places. |
| M706.3 | R | N6_S9_text | 20 |  | Row 3 draws (of 20) giving the same word; row 3 'Other photos' says same word on whole photos. |
| M706.4 | R | N6_S9_text | −17.0 [−28.6, −6.4] | M309.5 | Row 3 over sets: mean of seven per-set gains (constant .0407, true camera, cut), t interval 6 df [−28.6, −6.4]. |
| M706.w1 | R | N6_S9_text | 0 | M695.w2 | Row 3: no single benchmark left out changes the word. |
| M707.1 | T |  | 4 |  | 4. True camera, whole: worse |
| M707.2 | R | N6_S9_text | −6.7 [−9.7, −4.0] |  | Row 4: gain % of MoGe-2 plus .0407 over MoGe-2, true camera, whole photos (DIODE published), seven sets; 95% interval [−9.7, −4.0] over places. |
| M707.3 | M |  | 5 |  | HAMMER: within 5%, −1.9 [−5.4, 1.7] |
| M707.4 | R | N6_S9_text | −1.9 [−5.4, 1.7] |  | Row 4 with HAMMER left out: gain % of the constant over MoGe-2, true camera, whole photos, six sets; 95% interval [−5.4, 1.7]; word 'within 5%' (90% interval inside ±5). |
| M707.5 | R | N6_S9_text | 20 |  | Row 4 draws (of 20) giving the same word; 'Other photos' (cut) same word. |
| M707.6 | R | N6_S9_text | −3.3 [−27.9, 16.6] |  | Row 4 over sets: mean of seven per-set gains (constant, true camera, whole photos), t interval 6 df [−27.9, 16.6]. |
| M708.1 | T |  | 5 |  | 5. Row 4 minus row 3, points: less harm |
| M708.2 | T |  | 4 |  | 5. Row 4 minus row 3, points: less harm |
| M708.3 | T |  | 3, |  | 5. Row 4 minus row 3, points: less harm |
| M708.4 | R | N6_S9_text | 8.5 [6.7, 10.8] |  | Row 5: gain of the constant over MoGe-2 with true camera on whole photos minus that on cut photos, percentage points, seven sets, same redrawn places; 95% interval [6.7, 10.8]. |
| M708.5 | R | N6_S9_text | .5 [−.3, 1.4] |  | Row 5 with KITTI left out: whole minus cut difference of the constant's gain (true camera), points, [−.3, 1.4] over places; not shown. |
| M708.6 | R | N6_S9_text | 20 |  | Row 5 draws (of 20) giving the same word. |
| M709.1 | C | N6_S9_text | 18 |  | Number of published runs (models/sizes beside MoGe-2) counted in rows 6 to 11. |
| M710.1 | T |  | 6 |  | 6. Ahead, unknown camera |
| M710.2 | R | N6_S9_text | 20 |  | Row 6 (which of 18 published runs are ahead of MoGe-2, unknown camera, cut) draws of 20 giving the same word. |
| M710.w1 | R | N6_S9_text | 5 |  | Number of the 18 published runs with less size error than MoGe-2 with 95% interval over places above 0 (unknown camera, cut photos, seven sets): five, namely Depth Pro 2 (largest), MetricAnything, Uni |
| M710.w2 | R | N6_S9_text | 2 |  | Row 6 with KITTI left out: only Depth Pro 2 (largest) and MetricAnything stay ahead of MoGe-2. Cell also says: without iBims-1 not UniK3D-L or FoundationGeo-1.1; without HAMMER not FoundationGeo-1.1;  |
| M710.w3 | R | N6_S9_text | 0 |  | Row 6 over sets: none of the five leads is shown with the seven per-set gains as the sample (t interval, 6 df). |
| M711.1 | T |  | 7 |  | 7. Ahead of MoGe-2 plus the constant, unknown camera |
| M711.2 | R | N6_S9_text | 11.8 [.9, 20.5] |  | Row 7 with ETH3D left out: gain % of FoundationGeo-1.1 over MoGe-2 plus .0407, unknown camera, cut photos, six sets; 95% interval [.9, 20.5]. |
| M711.3 | R | N6_S9_text | 10.7 [.2, 19.7] | M546.4 | Row 7 with KITTI left out: gain % of Depth Pro 2 (largest) over MoGe-2 plus .0407, unknown camera, cut, six sets; [.2, 19.7], on the edge. |
| M711.4 | R | N6_S9_text | 20 |  | Row 7 draws (of 20) giving the same word. |
| M711.w1 | R | N6_S9_text | 2 |  | Number of published runs ahead of MoGe-2 plus .0407 (interval above 0), unknown camera, cut: two, Depth Pro 2 (largest) and MetricAnything. |
| M711.w2 | R | N6_S9_text | 2 |  | Row 7 with KITTI left out: the same two stay ahead (Depth Pro 2 largest on the edge). |
| M711.w3 | R | N6_S9_text | 0 |  | Row 7 over sets: none of the two leads is shown with sets as the sample. |
| M712.1 | T |  | 8 |  | 8. Ahead, each with its own constant (UniK3D-L: row 9) |
| M712.2 | T |  | 9 |  | 8. Ahead, each with its own constant (UniK3D-L: row 9) |
| M712.3 | R | N6_S9_text | 20 |  | Row 8 (runs ahead when each model incl. MoGe-2 has its own constant, unknown camera, cut) draws of 20 giving the same word. |
| M712.w1 | R | N6_S9_text | 2 |  | Runs clearly ahead of MoGe-2 when each has its own constant fitted on the other six sets (unknown camera, cut, UniK3D-L treated in row 9): Depth Pro 2 (largest) and MetricAnything. Without KITTI not M |
| M712.w2 | R | N6_S9_text | 0 |  | Row 8 over sets: none of its leads shown with sets as the sample. |
| M713.1 | T |  | 9 |  | 9. UniK3D-L, own constants: not shown |
| M713.2 | R | N6_S9_text | 10.2 [−.1, 19.1] |  | Row 9: gain % of UniK3D-L over MoGe-2, each with its own constant from the other six sets, unknown camera, cut; 95% interval [−.1, 19.1] over places. Cell says ahead when ETH3D, DDAD, DIODE or HAMMER  |
| M713.3 | R | N6_S9_text | 5.9 |  | Row 9 'Other photos': same own-constant gain of UniK3D-L over MoGe-2 on whole photos, unknown camera; word the same (not shown). |
| M713.4 | R | N6_S9_text | 6 |  | Row 9: of 20 further sets of draws, number giving 'not shown'. |
| M714.1 | T |  | 10 |  | 10. Ahead, true camera |
| M714.2 | R | N6_S9_text | 16.4 [2.3, 28.3] |  | Row 10 with KITTI left out: gain % of Depth Pro 2 (largest) over MoGe-2, true camera, cut, six sets; [2.3, 28.3] over places. |
| M714.4 | R | N6_S9_text | 20 |  | Row 10 (published runs ahead of MoGe-2, true camera) draws of 20 giving the same word. |
| M714.w1 | R | N6_S9_text | 0 |  | Number of the 18 published runs shown ahead of MoGe-2 with the true camera (cut photos, seven sets): none. |
| M715.1 | T |  | 11 |  | 11. Depth Pro 2 (largest), true camera: not shown |
| M715.2 | R | N6_S9_text | 8.8 [−5.9, 21.2] |  | Row 11: gain % of Depth Pro 2 (largest) over MoGe-2, true camera, cut, seven sets; 95% interval [−5.9, 21.2] over places. |
| M715.3 | T |  | 10 |  | KITTI: ahead, see row 10 |
| M715.4 | R | N6_S9_text | 20 |  | Row 11 draws (of 20) giving the same word. |
| M717.1 | T |  | 12 |  | 12. Ahead, of three that lead on cut photos |
| M717.2 | R | N6_S9_text | 4 |  | Row 12 (of MetricAnything, FoundationGeo-1.1, UniK3D-L, only MetricAnything ahead of MoGe-2 on whole photos, unknown camera): of 20 further sets of draws, number giving the same word. |
| M717.w1 | R | N6_S9_text | 3 |  | Number of models ahead of MoGe-2 on cut photos that were run again on whole photos: three (MetricAnything, UniK3D-L, FoundationGeo-1.1); on whole photos with unknown camera only MetricAnything is ahea |
| M717.w2 | R | N6_S9_text | 3 |  | Row 12 'Other photos': on cut photos all three are ahead of MoGe-2. |
| M717.w3 | R | N6_S9_text | 0 |  | Row 12 over sets: no lead shown with sets as the sample. |
| M718.1 | T |  | 13 |  | 13. MetricAnything: ahead |
| M718.2 | R | N6_S9_text | 14.9 [9.5, 20.2] |  | Row 13: gain % of MetricAnything over MoGe-2, whole photos, unknown camera, seven sets (DIODE published); [9.5, 20.2] over places. |
| M718.3 | R | N6_S9_text | 20.6 |  | Row 13 'Other photos': same gain on cut photos; word the same. |
| M718.4 | R | N6_S9_text | 20 |  | Row 13 draws (of 20) giving the same word. |
| M718.5 | R | N6_S9_text | 13.5 [−12.0, 33.2] |  | Row 13 over sets: mean of seven per-set gains of MetricAnything over MoGe-2, whole photos, unknown camera; t interval 6 df [−12.0, 33.2]. |
| M718.w1 | R | N6_S9_text | 0 |  | Row 13: no single benchmark left out changes the word. |
| M719.1 | T |  | 14 |  | 14. MetricAnything over MoGe-2 plus the constant: ahead |
| M719.2 | R | N7_tableS8_a | 7.7 [2.9, 12.4] | M687.7 | Row 14: gain % of MetricAnything over MoGe-2 plus .0407, whole photos, unknown camera, seven sets; [2.9, 12.4] over places. |
| M719.3 | R | N7_tableS8_a | 1.5 [−4.5, 7.0] |  | Row 14 with DDAD left out: gain % of MetricAnything over MoGe-2 plus .0407, whole photos, unknown camera; [−4.5, 7.0], not shown. |
| M719.5 | R | N7_tableS8_a | 13.8 |  | Row 14 'Other photos': same gain (over MoGe-2 plus .0407) on cut photos, unknown camera; word the same. |
| M719.6 | R | N7_tableS8_a | 20 |  | Row 14 draws (of 20) giving the same word. |
| M719.7 | R | N7_tableS8_a | 6.3 [−21.3, 27.7] |  | Row 14 over sets: mean of seven per-set gains of MetricAnything over MoGe-2 plus .0407, whole photos, unknown camera; t interval 6 df [−21.3, 27.7]. |
| M720.1 | T |  | 15 |  | 15. UniK3D-L: not shown |
| M720.2 | R | N7_tableS8_a | 9.5 [−.0, 18.1] |  | Gain (% cut in mean /e/ vs MoGe-2; positive = less error) of UniK3D-L on whole (uncut) photos, unknown camera, seven benchmarks (DIODE keeps its published errors), photos equal within place, places wi |
| M720.3 | R | N7_tableS8_a | 11.9 |  | Gain over MoGe-2 (% cut in mean /e/) of UniK3D-L on cut (published) photos, unknown camera, seven benchmarks, places and sets equal; verdict there 'ahead' (interval over places above 0). |
| M720.4 | R | N7_tableS8_a | 4 |  | Number of 20 further sets of place-bootstrap draws (other random starts) that give the same word ('not shown') for the gain of UniK3D-L over MoGe-2, whole photos, unknown camera, seven benchmarks. |
| M721.1 | T |  | 16 |  | 16. FoundationGeo-1.1: not shown |
| M721.2 | R | N7_tableS8_a | 4.2 [−6.8, 13.7] |  | Gain over MoGe-2 (% cut in mean /e/) of FoundationGeo-1.1, whole photos, unknown camera, seven benchmarks (DIODE published errors), places and sets equal; 95% interval over places. |
| M721.4 | R | N7_tableS8_a | 11.3 |  | Gain over MoGe-2 (% cut in mean /e/) of FoundationGeo-1.1 on cut photos, unknown camera, seven benchmarks, places and sets equal; verdict 'ahead'. |
| M721.5 | R | N7_tableS8_a | 20 |  | Number of 20 further bootstrap draw sets giving the same word ('not shown') for FoundationGeo-1.1 over MoGe-2, whole photos, unknown camera, seven benchmarks. |
| M722.1 | T |  | 17 |  | 17. UniDepthV2-L: behind |
| M722.2 | R | N7_tableS8_a | −19.6 [−32.6, −8.1] |  | Gain over MoGe-2 (% cut in mean /e/; negative = more error) of UniDepthV2-L, whole photos, unknown camera, seven benchmarks (DIODE published errors), places and sets equal; 95% interval over places. |
| M722.3 | R | N7_tableS8_a | −11.9 |  | Gain over MoGe-2 (% cut in mean /e/) of UniDepthV2-L on cut photos, unknown camera, seven benchmarks, places and sets equal. |
| M722.4 | R | N7_tableS8_a | 20 |  | Number of 20 further bootstrap draw sets giving the same word ('behind') for UniDepthV2-L over MoGe-2, whole photos, unknown camera. |
| M722.5 | R | N7_tableS8_a | −2.1 [−90.3, 45.2] |  | Same comparison (UniDepthV2-L over MoGe-2, whole photos, unknown camera) with the seven benchmarks as the sample: 95% t interval (6 df) over the seven per-set gains; sets' error ratios count equally,  |
| M723.1 | T |  | 18 |  | 18. Over MoGe-2 plus the constant: UniDepthV2-L behind; UniK3D-L, FoundationGeo-1.1 not shown |
| M723.2 | R | N7_tableS8_a | −29.6 |  | Gain (% cut in mean /e/) of UniDepthV2-L over MoGe-2 plus the constant .0407, whole photos, unknown camera, seven benchmarks (DIODE published errors), places and sets equal. |
| M723.3 | R | N7_tableS8_a | 1.9 |  | Gain of UniK3D-L over MoGe-2 plus the constant .0407, whole photos, unknown camera, seven benchmarks, places and sets equal. |
| M723.4 | R | N7_tableS8_a | −3.9 |  | Gain of FoundationGeo-1.1 over MoGe-2 plus the constant .0407, whole photos, unknown camera, seven benchmarks, places and sets equal. |
| M723.5 | R | N7_tableS8_a | 20 |  | Number of 20 further bootstrap draw sets giving the same words for the three gains of row 18 (UniDepthV2-L, UniK3D-L, FoundationGeo-1.1 over MoGe-2 plus the constant, whole photos, unknown camera). |
| M723.w1 | R | N7_tableS8_a | 0 |  | Number of single benchmarks (of seven) whose leaving out changes the word of any of the three row-18 gains (over MoGe-2 plus the constant, whole photos, unknown camera): none. |
| M723.w2 | R | N7_tableS8_a | 0 |  | Number of the three row-18 results shown with the seven benchmarks as the sample (95% t interval, 6 df, excluding 0): none. |
| M725.1 | T |  | 19 |  | 19. MetricAnything: less |
| M725.2 | R | N7_tableS8_a | −5.6 [−6.9, −4.4] |  | Change in the gain of MetricAnything over MoGe-2, whole minus cut photos, percentage points, unknown camera, seven benchmarks (DIODE unchanged, published errors), places and sets equal; 95% interval o |
| M725.3 | R | N7_tableS8_a | 20 |  | Number of 20 further draw sets giving the same word ('less') for the whole-minus-cut change of MetricAnything's gain. |
| M726.1 | T |  | 20 |  | 20. UniK3D-L: no change shown, under 5 |
| M726.2 | M |  | 5 |  | 20. UniK3D-L: no change shown, under 5 |
| M726.3 | R | N7_tableS8_a | −2.3 [−5.0, .2] |  | Change in the gain of UniK3D-L over MoGe-2, whole minus cut photos, points, unknown camera, seven benchmarks, places and sets equal; 95% interval over places, same redraws for both. |
| M726.4 | R | N7_tableS8_a | 20 |  | Number of 20 further draw sets giving the same word ('no change shown, under 5') for the whole-minus-cut change of UniK3D-L's gain. |
| M727.1 | T |  | 21 |  | 21. FoundationGeo-1.1: less |
| M727.2 | R | N7_tableS8_a | −7.1 [−9.6, −4.8] |  | Change in the gain of FoundationGeo-1.1 over MoGe-2, whole minus cut photos, points, unknown camera, seven benchmarks, places and sets equal; 95% interval over places, same redraws. |
| M727.3 | R | N7_tableS8_a | 20 |  | Number of 20 further draw sets giving the same word ('less') for the whole-minus-cut change of FoundationGeo-1.1's gain. |
| M728.1 | T |  | 22 |  | 22. UniDepthV2-L: less |
| M728.2 | R | N7_tableS8_a | −7.7 [−10.5, −4.9] |  | Change in the gain of UniDepthV2-L over MoGe-2, whole minus cut photos, points, unknown camera, seven benchmarks, places and sets equal; 95% interval over places, same redraws. |
| M728.3 | R | N7_tableS8_a | 20 |  | Number of 20 further draw sets giving the same word ('less') for the whole-minus-cut change of UniDepthV2-L's gain. |
| M728.w1 | R | N7_tableS8_a | 0 |  | Number of single benchmarks whose leaving out changes the word 'less' for the whole-minus-cut change of UniDepthV2-L's gain (unknown camera): none. |
| M730.1 | T |  | 23 |  | 23. Ahead, of the four models of rows 13 to 17 |
| M730.2 | T |  | 13 |  | 23. Ahead, of the four models of rows 13 to 17 |
| M730.3 | T |  | 17 |  | 23. Ahead, of the four models of rows 13 to 17 |
| M730.4 | R | N7_tableS8_a | 17.7 [11.0, 23.8] |  | Gain over MoGe-2 (% cut in mean /e/) of UniK3D-L, whole photos, true camera, with HAMMER left out (six benchmarks), places and sets equal; 95% interval over places. |
| M730.5 | R | N7_tableS8_a | 20 |  | Number of 20 further draw sets giving the same word ('none shown') for the four models over MoGe-2, whole photos, true camera. |
| M730.w1 | C | N7_tableS8_a | 4 |  | Number of models in rows 13 to 17 (MetricAnything, UniK3D-L, FoundationGeo-1.1, UniDepthV2-L) run again on whole photos. |
| M730.w2 | R | N7_tableS8_a | 0 |  | Number of those four models shown ahead of MoGe-2 (95% interval over places above 0) on whole photos with the true camera, seven benchmarks (DIODE published errors), places and sets equal: none. |
| M733.1 | R | N7_tableS8_a | 10 |  | Of the pairs of a larger and a smaller size of one model among the 18 published runs (cut photos, unknown camera, seven benchmarks), number decided with the benchmarks as the sample (95% t interval, 6 |
| M733.2 | C | N7_tableS8_a | 13 |  | Number of pairs of a larger and a smaller size of one model among the 18 published runs that are compared over sets. |
| M733.3 | A | N7_tableS8_a | 21 |  | Number of pairs among seven models: 7·6/2 = 21. |
| M733.w1 | C | N7_tableS8_a | 7 |  | Number of 'newer large models' among the 18 published runs compared pairwise over sets. |
| M733.w2 | R | N7_tableS8_a | 0 |  | Number of the 21 pairs among the seven newer large models decided with the benchmarks as the sample (t interval, 6 df), cut photos, unknown camera: none. |
| M735.1 | C | N7_tableS8_a | 18 |  | Number of published runs of section 5.5 covered by the one simultaneous band for row 6. |
| M735.2 | T |  | 6 |  | ll 18 runs of row 6 gives no reading, because its control failed: with the errors of each run and of |
| M735.3 | R | N7_tableS8_a | 17.2 |  | Chance control of the one simultaneous band over the 18 runs (gain over MoGe-2, cut photos, unknown camera): errors of each run and MoGe-2 swapped at random so no run is ahead; percent of 400 cases in |
| M735.4 | M |  | 400 |  | hing in 17.2% of 400 cases, where 5% were meant. Single intervals of the kind that we print erred in |
| M735.5 | M |  | 5 |  |  400 cases, where 5% were meant. Single intervals of the kind that we print erred in 7.7% of 7,200 s |
| M735.6 | R | N7_tableS8_a | 7.7 |  | Percent of chance-swapped comparisons (18 runs vs MoGe-2 × 400 cases) in which the single 95% place-bootstrap interval of the printed kind excluded 0. |
| M735.7 | A | N7_tableS8_a | 7,200 |  | Number of single chance comparisons: 18 runs × 400 cases = 7,200. |
| M735.8 | M |  | 5.0 |  | til chance gave 5.0%. This changes only the two sets with the fewest places, ETH3D and HAMMER. By ru |
| M735.9 | M |  | 10 |  |  made-up gain of 10% in 92.75% of 400 cases, where 93% were asked for (ours: 90.25%).        As a de |
| M735.10 | R | N7_tableS8_a | 92.75 |  | Coverage check: percent of 400 cases in which the widened intervals held a made-up gain of 10%. |
| M735.11 | M |  | 400 |  | 0% in 92.75% of 400 cases, where 93% were asked for (ours: 90.25%).        As a description, they ch |
| M735.12 | M |  | 93 |  | 400 cases, where 93% were asked for (ours: 90.25%).        As a description, they change three entri |
| M735.13 | R | N7_tableS8_a | 90.25 |  | Coverage check: percent of 400 cases in which the paper's ordinary (unwidened) intervals held the made-up gain of 10%. |
| M735.14 | T |  | 6 |  | ntries behind row 6 and no other row: FoundationGeo-1.1 is no longer shown ahead (11.3 [−.2, 21.1]), |
| M735.15 | R | N7_tableS8_a | 11.3 [−.2, 21.1] |  | Gain over MoGe-2 of FoundationGeo-1.1, cut photos, unknown camera, seven benchmarks, places and sets equal, with the interval widened (calibrated on ETH3D and HAMMER so chance gives 5.0%). |
| M735.w1 | C | N7_tableS8_a | 2 |  | Number of benchmarks whose intervals the widening changes (ETH3D and HAMMER, the two with fewest places). |
| M735.w2 | R | N7_tableS8_a | 3 |  | Number of entries behind row 6 (verdicts of the 18 runs, cut photos, unknown camera) that change under the widened intervals. |
| M735.w3 | R | N7_tableS8_a | 0 |  | Number of rows of Table S8 other than row 6 whose entries change under the widened intervals: none. |
| M735.w4 | R | N7_tableS8_a | 5 |  | Number of the 18 runs shown ahead of MoGe-2 (cut photos, unknown camera) with the ordinary intervals, before widening. |
| M735.w5 | R | N7_tableS8_a | 4 |  | Number of the 18 runs shown ahead of MoGe-2 (cut photos, unknown camera) with the widened intervals. |
| M735.w6 | R | N7_tableS8_a | 1 |  | Number of smaller Depth Pro 2 sizes that are no longer shown behind MoGe-2 under the widened intervals (besides UniDepthV2-L), cut photos, unknown camera. |
| M737.1 | M |  | 8 |  | .** Our blocks of 8 photo numbers on NYUv2 and 80 frame numbers on DDAD do not follow the real place |
| M737.2 | M |  | 80 |  | ers on NYUv2 and 80 frame numbers on DDAD do not follow the real places (37 of the 50 on DDAD mix tw |
| M737.3 | C | N7_tableS8_a | 37 |  | Number of the 50 DDAD frame-number blocks that mix two or three real scenes. |
| M737.4 | C | N7_tableS8_a | 50 |  | Number of DDAD frame-number blocks used as places. |
| M737.5 | C | N7_tableS8_a | 215 |  | Number of real rooms among the NYUv2 photos. |
| M737.6 | C | N7_tableS8_a | 50 |  | Number of real scenes of DDAD. |
| M737.7 | C | N7_tableS8_a | 23 |  | Number of drives of DDAD (scenes starting at most 60 s apart count as one drive). |
| M737.8 | C | N7_tableS8_a | 82 |  | Number of statements on the list that was recounted with other groupings of photos into places (real NYUv2 rooms, DDAD scenes or drives, larger blocks). |
| M737.9 | R | N7_tableS8_a | 22 |  | Number of the 82 listed statements whose verdict word changes under at least one of the other place groupings (NYUv2 rooms, DDAD scenes or drives, larger blocks), in either direction. |
| M737.10 | C | N7_tableS8_a | 35 |  | Number of the 82 listed statements that could not be recounted under the other groupings, or only in part. |
| M737.w1 | C | N7_tableS8_a | 2 |  | Lower number of real scenes mixed within a mixing DDAD block. |
| M737.w2 | C | N7_tableS8_a | 3 |  | Upper number of real scenes mixed within a mixing DDAD block. |
| M739.1 | T |  | 1 |  | lace.** [E] *Rows 1 and 2, and UniK3D-L in row 3, are on the edge: other draws of our own blocks can |
| M739.2 | T |  | 2, |  |  [E] *Rows 1 and 2, and UniK3D-L in row 3, are on the edge: other draws of our own blocks can change |
| M739.3 | T |  | 3, |  |  UniK3D-L in row 3, are on the edge: other draws of our own blocks can change their word too.* *Larg |
| M739.4 | C | N7_tableS8_a | 6 |  | Number of places on NYUv2 with the largest blocks (256 photo numbers each). |
| M739.5 | M |  | 256 |  | our times as many photo numbers, or the largest on NYUv2 (6 blocks of 256). "Same": the word stays.* |
| M739.w1 | M |  | 4 |  |  |
| M743.1 | T |  | 15 |  | UniK3D-L over MoGe-2, row 15 |
| M743.2 | R | N8_tableS8_b | 9.5 [−.0, 18.1] | M720.2 | Gain over MoGe-2 of UniK3D-L, whole photos, unknown camera, seven benchmarks, interval over the printed places. |
| M743.3 | R | N8_tableS8_b |  [.4, 18.3] |  | 95% interval over places of the gain of UniK3D-L over MoGe-2 (whole photos, unknown camera, seven benchmarks) with real groups as places (NYUv2 rooms, DDAD scenes or drives). |
| M743.4 | R | N8_tableS8_b |  [.3, 18.5] |  | 95% interval over places of the gain of UniK3D-L over MoGe-2 (whole photos, unknown camera, seven benchmarks) with four-times-larger blocks on NYUv2/DDAD as places. |
| M743.w1 | M |  | 4 |  |  |
| M744.1 | T |  | 14 |  | MetricAnything over MoGe-2 plus the constant, row 14 without KITTI |
| M744.2 | R | N8_tableS8_b | 5.0 [−.1, 9.9] |  | Gain of MetricAnything over MoGe-2 plus the constant .0407, whole photos, unknown camera, KITTI left out (six benchmarks), places and sets equal; 95% interval over the printed places. |
| M744.3 | R | N8_tableS8_b |  [.3, 10.4] |  | 95% interval of the gain of MetricAnything over MoGe-2 plus the constant (whole photos, unknown camera, without KITTI) with real groups as places (NYUv2 rooms, DDAD scenes or drives). |
| M745.1 | T |  | 6 |  | Runs of row 6 ahead without DIODE |
| M745.2 | R | N8_tableS8_b |  [.2, 15.9] |  | With DDAD drives as places and DIODE left out: 95% interval of the gain over MoGe-2 of Depth Pro 2 L (cut photos, unknown camera), which then is also shown ahead. |
| M745.3 | R | N8_tableS8_b |  [.6, 22.8] |  | With four-times-larger blocks as places and DIODE left out: 95% interval of the gain over MoGe-2 of UniK3D-L (cut photos, unknown camera), which then is also shown ahead. |
| M745.w1 | M |  | 4 |  |  |
| M746.1 | R | N8_tableS8_b | −10.8 [−19.6, −2.4] |  | Gain of MoGe-2 plus the constant over MoGe-2 on NYUv2 alone, whole photos, true camera (negative = more error), 95% interval over the 157 blocks. |
| M746.2 | R | N8_tableS8_b |  [−25.1, 1.6] |  | Same gain (constant over MoGe-2, NYUv2, whole photos, true camera) 95% interval with the largest blocks (6 blocks of 256) as places. |
| M747.1 | R | N8_tableS8_b | 11.4 [5.0, 17.2] |  | Gain of MoGe-2 plus the constant over MoGe-2 on NYUv2 alone, whole photos, unknown camera, 95% interval over the 157 blocks. |
| M747.2 | R | N8_tableS8_b |  [−2.5, 23.2] |  | Same gain (constant, NYUv2, whole photos, unknown camera) 95% interval with the largest blocks (6 of 256) as places. |
| M748.1 | R | N8_tableS8_b | .46 [.26, .61] |  | Place part c_place (two lines: MoGe = mean errors of MoGe-2 and MetricAnything; Uni = UniDepthV2-L and UniK3D-L) on DDAD, whole photos, unknown camera, 95% interval over the 50 blocks. |
| M748.2 | R | N8_tableS8_b |  [−.04, .82] |  | 95% interval of c_place on DDAD, whole photos, unknown camera, with four-times-larger blocks (320 frame numbers) as places. |
| M748.w1 | M |  | 4 |  |  |
| M749.1 | R | N8_tableS8_b | .29 [−.07, .56] |  | Place part c_place on DDAD (cut photos, unknown camera) with UniDepthV2-L removed (Uni line = UniK3D-L alone), 95% interval over the 50 blocks. |
| M749.2 | R | N8_tableS8_b | .65 [.12, .90] |  | c_place on DDAD (cut photos, unknown camera) without UniDepthV2-L, with four-times-larger blocks as places; point and 95% interval. |
| M749.w1 | M |  | 4 |  |  |
| M750.1 | R | N8_tableS8_b | −8.2 [−18.4, 1.5] |  | Table 4 'against the better line' on NYUv2: cut in root mean square error of the average of the two lines vs the better line (%, negative = average worse), cut photos, unknown camera; 95% interval ove |
| M750.2 | R | N8_tableS8_b | −8.5 [−26.6, 6.5] |  | Same quantity (average of the two lines against the better line, % cut in RMSE) on DDAD, cut photos, unknown camera; 95% interval over the 50 blocks. |
| M750.3 | R | N8_tableS8_b |  [−32.6, −.8] |  | 95% interval of average-against-better-line on NYUv2 (cut, unknown camera) with four-times-larger blocks as places; wholly below 0. |
| M750.4 | R | N8_tableS8_b |  [−40.5, −5.2] |  | 95% interval of average-against-better-line on DDAD (cut, unknown camera) with four-times-larger blocks as places; wholly below 0. |
| M750.w1 | M |  | 4 |  |  |
| M751.1 | R | N8_tableS8_b | .06 [−.08, .19] |  | Shared part c of the two lines (MoGe: MoGe-2, MetricAnything; Uni: UniDepthV2-L, UniK3D-L) on NYUv2 with the true camera, cut photos, 95% interval over the 157 blocks. |
| M751.2 | T |  | 0, |  | above 0, .17 [.04, .28] |
| M751.3 | R | N8_tableS8_b | .17 [.04, .28] |  | c on NYUv2, true camera, cut photos, with real groups as places (the 215 rooms); point and 95% interval. |
| M751.4 | T |  | 0, |  | largest: below 0, −.43 [−.65, −.25] |
| M751.5 | R | N8_tableS8_b | −.43 [−.65, −.25] |  | c on NYUv2, true camera, cut photos, with the largest blocks (6 of 256 photo numbers) as places; point and 95% interval. |
| M756.1 | M |  | 90 |  |  as we measured, 90% intervals from our blocks held the true value in only 32.5% of 200 cases on NYU |
| M756.2 | R | N8_tableS8_b | 32.5 |  | Simulation on made-up data whose neighbouring places are about as alike as measured on NYUv2: the percent of 200 simulated cases in which the 90% interval, made by redrawing our NYUv2 blocks (157 bloc |
| M756.3 | M |  | 200 |  | n only 32.5% of 200 cases on NYUv2 and in 63% on DDAD. Real rooms (27%), scenes (69.5%) and drives ( |
| M756.4 | R | N8_tableS8_b | 63 |  | Same simulation as M756.2 for DDAD, made-up data about as alike between neighbours as measured there: percent of simulated cases (presumably 200) in which the 90% interval from our 50 blocks of 80 fra |
| M756.5 | R | N8_tableS8_b | 27 |  | Same coverage simulation on NYUv2 with the 215 real rooms taken as the places redrawn: percent of simulated cases in which the 90% interval held the true value. Unit %. |
| M756.6 | R | N8_tableS8_b | 69.5 |  | Same coverage simulation on DDAD with the 50 real scenes as the places redrawn: percent of simulated cases in which the 90% interval held the true value. Unit %. |
| M756.7 | R | N8_tableS8_b | 70.5 |  | Same coverage simulation on DDAD with the 23 drives as the places redrawn: percent of simulated cases in which the 90% interval held the true value. Unit %. |
| M756.8 | C | N8_tableS8_b | 6 |  | Number of blocks on NYUv2 in the largest blocking tried (blocks of 256 photo numbers). |
| M756.9 | R | N8_tableS8_b | 84 |  | Same coverage simulation on NYUv2 with the 6 largest blocks (256 photo numbers each) as the places redrawn: percent of simulated cases in which the 90% interval held the true value. Unit %. |
| M756.10 | R | N8_tableS8_b | 10 |  | Effective number of independent places of NYUv2 under a model in which what neighbouring places share is chance: the number of independent places that would be worth as much as the 157 blocks, given t |
| M756.11 | C | N8_tableS8_b | 157, |  | Number of places used on NYUv2: blocks of 8 photo numbers. |
| M756.12 | R | N8_tableS8_b | 15, |  | Effective number of independent places of DDAD under the same chance-sharing model as M756.10, against its 50 blocks of 80 frame numbers. Rounded ('about'). |
| M756.13 | C | N8_tableS8_b | 50 |  | Number of places used on DDAD: blocks of 80 frame numbers. |
| M756.14 | R | N8_tableS8_b | .004 |  | NYUv2, MoGe line (MoGe-2 and MetricAnything; line error is the mean of the members' signed size errors at a place): p value of the test that errors of neighbouring rooms (in photo-number order) are st |
| M756.15 | R | N8_tableS8_b | .001 |  | Same test as M756.14 for the Uni line (UniDepthV2-L and UniK3D-L); the p value is below .001. |
| M756.w1 | C | N8_tableS8_b | 6 | M756.8 | 'six places are too few': restates the 6 largest blocks of NYUv2. |
| M756.w2 | T |  | 2 |  |  |
| M758.1 | R | N8_tableS8_b | 5.1 [−3.6, 12.5] |  | Gain (cut in average /e/, %; positive means Depth Pro 2 L is better) of plain Depth Pro 2 L over MoGe-2 plus MoGe-2's own constant fitted on the other six benchmarks. Seven benchmarks, unknown camera, |
| M758.2 | R | N8_tableS8_b | 13.7 |  | Smallest gain (%) that the seven benchmarks can just show (decide with a 95% interval over places), taken as the middle value (median) over model pairs. Unknown camera, cut photos. |
| M758.3 | R | N8_tableS8_b | 20 |  | Number of the further sets of random draws (out of 20) that give the same word as the printed verdict for this comparison: the lead of Depth Pro 2 L over MoGe-2 with its constant is not shown. |
| M758.4 | M |  | 20 |  | dle pair). 20 of 20 sets of draws say the same. Of the 18 leads over other models none falls that lo |
| M758.5 | R | N8_tableS8_b | 18 |  | Count of leads shown (95% interval above 0) of one plain model over another plain older model other than MoGe-2, over the ordered pairs among the eight large published models. Seven benchmarks, unknow |
| M758.6 | R | N8_tableS8_b | 5.0 [.6, 9.9] |  | Gain (%) in average /e/ of MoGe-3 plus its own constant (fitted on the other six benchmarks) over plain MoGe-3. Seven benchmarks, unknown camera, cut photos; 95% interval [.6, 9.9] over places; positi |
| M758.7 | R | N8_tableS8_b | 4.2 [.6, 8.5] |  | Gain (%) of MoGe-2 plus its own constant (from the other six benchmarks) over plain MoGe-2. Seven benchmarks, unknown camera, cut photos; 95% interval [.6, 8.5] over places. |
| M758.8 | R | N8_tableS8_b | −5.1 [−8.2, −2.8] |  | Gain (%) of Depth Pro plus its own constant (from the other six benchmarks) over plain Depth Pro. Seven benchmarks, unknown camera, cut photos; 95% interval [−8.2, −2.8] over places; negative means th |
| M758.9 | R | N8_tableS8_b | −1.7 [−3.3, −.7] |  | Gain (%) of FoundationGeo-1.1 plus its own constant (from the other six benchmarks) over plain FoundationGeo-1.1. Seven benchmarks, unknown camera, cut photos; 95% interval [−3.3, −.7] over places; ne |
| M758.w1 | M |  | 8 |  |  |
| M758.w2 | M |  | 6 |  |  |
| M758.w3 | R | N8_tableS8_b | 4 |  | Number of the other seven large models whose plain version has a shown lead (95% interval above 0) in average /e/ over plain MoGe-2. Seven benchmarks, unknown camera, cut photos. |
| M758.w4 | A | N8_tableS8_b | 0.5 |  | The claim that the Depth Pro 2 L lead of 5.1% is less than half of the just-showable gap of 13.7%: check 5.1 < 13.7/2 = 6.85. |
| M758.w5 | R | N8_tableS8_b | 0 |  | Of the 18 shown leads over older models other than MoGe-2, the number whose value beside the older model's own constant (from the other six sets) falls as low as the Depth Pro 2 L lead over MoGe-2 (5. |
| M758.w6 | R | N8_tableS8_b | 1 |  | Of the 18 shown leads over older models other than MoGe-2, the number no longer shown (95% interval not excluding 0) once the older model gets its own constant: MetricAnything over UniK3D-L. Seven ben |
| M758.w7 | R | N8_tableS8_b | 4 |  | Number of the eight models for which the gain of the own constant over the plain model is not shown (the 95% interval includes 0): the eight minus MoGe-3, MoGe-2, Depth Pro and FoundationGeo-1.1. |
| M758.w8 | R | N8_tableS8_b | 1 |  | With the largest sizes of Depth Pro 2 and MoGe-3 in place of the large ones among the eight models: the number of leads that fall so low once the older model gets its constant is one, the lead over Mo |
| M758.w9 | T |  | 2 |  |  |
