# Review of paper draft 1
Filed by the lead 2026-12-23 13:45 EST. Three independent readers (numbers, referee, wording) read `PAPER_DRAFT.md` (commit 29d38b2) without seeing each other; an editor checked and merged their points. Scripts: `code/paper_review/`. The lead checked point 1 with separate code (`code/lead_x10/avg_vs_lines.py`): the editor's values hold.

## The editor's view
Nearly all printed numbers are right; the draft fails on what it lets the reader conclude. The worst fault is the gain of averaging: it is measured against the pooled error of both lines, and the draft never says so. In its own example averaging is 15% worse than the better line, and on nine of ten exposed sets the average does not beat the better line. Seven more statements are false or out of date: the five averaged models, the truck counts, the multi-view sentence, common origin, how intervals are made, the changed rule of the network, and the last sentence of the paper. The abstract and conclusion leave out what weakens each result: camera unknown, shared encoders and training sets, the claim needing both sets, the open gain over the best single model, and the network having failed. The frame should change in part: keep the question and the registered test, but lead with c and its interval as a measurement, say early that some sharing was expected, and present averaging as protection when nobody knows which model is better. The two controls stay as the second story, are applied to the paper's own Table 1, and the failed search moves to the supplement. Before registration, correct reports/PAPER_ENDINGS.md in the same places, add "average against each line alone" to section 9 of the plan, and commit both, because those sentences are frozen after that.

## Accepted points
### 1. Wrong
**Where:** PAPER_DRAFT.md lines 99-107: "It is 0 for unrelated errors and 1 for equal ones. It fixes what averaging the two lines can bring in root mean square error", "averaging gains 2.4%"; line 183: "keeps {{SQUARED_SHARE_PASS}} of one line's squared error". The same fault is in PAPER_ENDINGS.md lines 78, 92, 106 and 122.

**Problem:** The gain has no stated reference. The formula compares the average with the pooled error of both lines, which nobody can use, not with a single line. In the draft's own example the pooled error is .117, the average has .114 and line b alone .099. So averaging is 15% worse than the better line while the text says it "gains 2.4%". (1 + c)/2 is the share of the MEAN of the two squared errors: in the example .95 of the mean, but .74 of line a and 1.33 of line b. Also, c = 0 needs unrelated errors AND at least one line that is right on average, and lines of unequal size never reach 1. "Gain" already means the cut in average |e| (line 79), so one word has two meanings.

**Fix:** Lines 101-103: "with means over places. c is 1 only when the errors are equal, and 0 when they are unrelated and at least one line is right on average. A common offset raises c, opposite offsets can push it below 0, and lines of unequal accuracy cannot reach 1. Let R = √((mean(a²) + mean(b²))/2) be the pooled error of the two lines. The root mean square error of their average lies below R by
> cut = 1 − √((1 + c)/2)."
Line 105: "With c = 0 the cut is 29%, with c = .15 it is 24%, with c = .50 it is 13%. It is measured against the pooled error, not against the better line, and it cannot be compared with the gain of section 3.1."
Line 107, end: "This gives c = .90 and a cut of 2.4%, from .117 to .114. Line b alone has .099. So here averaging is 15% worse than the better line, although the formula shows a cut."
Line 183: "What this means in practice: the squared error of the average is {{SQUARED_SHARE_PASS}} of the mean of the two lines' squared errors. Against the MoGe line alone its root mean square error is {{CUT_OVER_MOGE}}% lower, against the Uni line alone {{CUT_OVER_UNI}}% lower (a minus sign means higher)."
Use "cut" for this measure in 5.2, abstract, Table 2 and conclusion.
PROTOCOL.md section 9, before registration: add "the average against each of the two lines alone".
PAPER_ENDINGS.md: lines 78, 92 and 106, write "the root mean square error of their average was {{GAIN}}% below the pooled error of the two lines" instead of "helps" or "gained". Line 122: delete "For a user it means that averaging the two lines still pays: it gained {{GAIN}}% on {{SET_R}}." On KITTI, the exposed example of this very case, the average lies 42% below the pooled error but is 3% worse than the Uni line alone.

### 2. Wrong
**Where:** Line 156: "that of a plain average of five models is .097"; line 284: "the average of five models gains 33.3%"

**Problem:** Section 3.2 says "We use five public models" and names MetricAnything. The averaged five are others: MoGe-2, FoundationGeo, Depth Pro 2 L, UniDepthV2-L, UniK3D-L (r10_dimed.py, DISTINCT). My recount for the five of 3.2 gives .100, so the number is tied to the wrong models. Depth Pro 2 is never introduced and is missing from the references. Line 156 also holds back known intervals: N296 and the script were committed with the draft (29d38b2). "That single model" is not one model: it is MetricAnything on six sets and FoundationGeo on DDAD.

**Fix:** Line 156, from "and that of a plain average": "and that of a plain average of five models (MoGe-2, FoundationGeo, Depth Pro 2 L, UniDepthV2-L, UniK3D-L; not the five of section 3.2) is .097; here photos count equally within a data set. [E] The average gains 22.7% [17.6, 27.1] over the model that did best on the other six sets (MetricAnything for six sets, FoundationGeo for DDAD). [E] This interval keeps that choice fixed. If the choice is repeated in every draw it is [10.1, 33.2]. [E] Against one fixed model the gain is smaller: 15.6% [9.6, 20.3] over MetricAnything and 12.8% [2.9, 22.7] over the largest Depth Pro 2, which was not on our list. The last three intervals were computed later. [E]"
Line 284: "the five-model average of section 5.1 gains 33.3% [27.2, 38.9] with unknown camera and 10.0% [.8, 17.4] with known camera (photos equal within a set, as there)".
Add reference: "P. Hu, M. Mihajlovic, L. Duong, L. Lipson, W. Dong, A. Delaunoy, S. R. Richter, V. Koltun. Depth Pro 2: Sharp and Temporally Consistent Metric Monocular Depth. arXiv 2611.26603, 2026."

### 3. Wrong
**Where:** Line 302: "More views of one scene did not remove the error either. Sharing one size over all frames of an ARKitScenes video changed the error by −1.6% [−10.7, 4.3]."

**Problem:** The sign is turned round: −1.6 is the gain, so the error rose from .109 to .111. Only the set that fits the sentence is shown. The same step cut the error by 23.8% [12.4, 35.8] on ten ETH3D scenes (gate2_eth3d.json, L2, ALL abs_e) and made it about five times as large on Argoverse 2 (gain −413.6% [−963.8, −45.4], N199).

**Fix:** "Sharing one size over all views of a scene gave no steady help. On ARKitScenes video it made the error 1.6% larger (gain −1.6% [−10.7, 4.3]), on ten ETH3D scenes it made it 23.8% [12.4, 35.8] smaller, and on Argoverse 2 it made it about five times as large. [E]" Delete "Views of one room share their bias." Give the ETH3D value a row in NUMBERS.md.

### 4. Wrong
**Where:** Line 206: "The label “line” is bookkeeping, not an explanation. Once the measured correlation of two models' errors is taken into account, common origin adds little: −1.1 points ... −2.3 points"

**Problem:** The project's own files do not support "adds little". LINES_RESULT.md holds a third value, −4.2 [−5.6, −2.3], for the line table fixed first, and the draft leaves it out. The −1.1 and −2.3 use labels in which UniDepthV2 and UniK3D are two families (a_dimed.py, FAM), which is not the definition of section 3.2. I reran the numbers reader's script: −3.0 [−5.2, −.1] for the labels of 3.2. The unit is points per standard deviation of the label, and the intervals redraw models, not places. FINAL_REPORT 6.2 dropped this claim because the answer depends on the labels.

**Fix:** "Does common origin still matter once the correlation of two models' errors is known? The answer depends on the labels. The effect on the pair's gain, in points per standard deviation of the label, is −1.1 [−3.6, .8] if UniDepthV2, UniK3D and FoundationGeo are three families of their own, −2.3 [−4.5, −.3] if FoundationGeo is counted with MoGe, and −4.2 [−5.6, −2.3] with the line table we had fixed first (this one computed later). These intervals redraw models, not places. We draw no conclusion. [E]" Print −3.0 only after a script is committed. Keep the two sentences that follow ("What a user should look for ...", "about 9.5% worse").

### 5. Wrong
**Where:** Line 124: "78 places over 1 km apart, in 57 map cells of 5 × 5 km"; comment in line 129

**Problem:** Out of date. D57 dropped three truck places because a format check had read their laser. PROTOCOL.md section 3 has 75 places in 55 cells.

**Fix:** "{{N_TRUCK_PLACES}} places over 1 km apart, in {{N_TRUCK_CELLS}} map cells of 5 × 5 km", today 75 and 55. Comment: "75 and 55: PROTOCOL.md section 3, D57; count again after the truth rules". Do the same for 105 groups and 168 scenes. code/driver_x8/x8_odds.py line 21 still draws 78 places; rerun it with 75 before the odds are printed.

### 6. Wrong
**Where:** Line 79: "Brackets are 95% intervals from resampling whole places, not single photos."

**Problem:** Untrue for section 5.1, for Table 3 and its bullets, and for the 33.3% and 10.0% in 5.5: there every photo of NYUv2, DDAD and iBims-1 is its own place. The two intervals on common origin redraw models. The data sets are always held fixed, which a reader must know: the effect of the constant runs from −8.6% (ETH3D) to 19.7% (KITTI).

**Fix:** "Brackets are 95% intervals from redrawing whole places. Exceptions: in section 5.1, in Table 3 and its bullets, and for the five-model average in 5.5, every photo of NYUv2, DDAD and iBims-1 counts as its own place; the intervals on common origin in 5.3 redraw models; the main test redraws capture groups and map cells. The data sets themselves are kept fixed, so an interval says how sure we are about these sets, not about a new one." Name the same places in line 319. Note: pooling neighbouring frames barely moves 5.1 in my recount (22.7 [17.8, 27.2] against [18.0, 26.8]). Say so only after a script is committed.

### 7. Wrong
**Where:** Line 343, last sentence of the paper: "Part of the error is shared between the lines, with the camera and without it. [E]"; line 341: "another version of the same model adds less"; line 339

**Problem:** The last sentence states a general rule that the data contradict: on DIODE with the camera c_place is −.52 [−.78, −.15], and c itself is about 0 or below on NYUv2 (.06), DDAD (−.10) and KITTI (−.28). CLAIM2_RULING forbids writing it as a general rule. The lesson on Depth Pro 2 leaves out the sentence that the ruling requires beside it. What was measured was another model of the same line, not another version. PAPER_ENDINGS.md copies the last two paragraphs of this conclusion (P3), so a fix here fixes all endings.

**Fix:** Line 339 (ending B): "On {{SET_PASS}}, with the camera unknown, two separately developed lines of metric depth models got the size wrong together (c = {{C_PASS}}). The root mean square error of their average was {{GAIN_PASS}}% below the pooled error of the two lines, not the 29% expected of unrelated errors with zero mean; on {{SET_OPEN}} this {{OUTCOME_OPEN}}. The claim we had registered needed both sets, so it is not shown as a whole. [F] A fixed average of four models had 16.5% [5.2, 27.6] less size error than the model we had named in advance, on photos that were new to us. [F] It is not shown to beat the best single model there (8.1% [−8.2, 21.1]). [P]"
Line 341: "Two suggestions follow; both rest on photos seen before. When averaging, look for a second model of similar accuracy whose errors differ; on the benchmarks another model of the same line added less over the pair's mean. [E] When reporting progress in size, show the baseline with one constant fitted elsewhere, and both models with the true camera. Of 18 published runs, five had less size error than our baseline without the camera, with an interval above 0; against the baseline plus the constant two of the five still did; with the true camera none of the 18 did, though the largest Depth Pro 2 kept a lead of 8.8% [−6.0, 21.0], so a real lead is not ruled out. [E]"
Line 343, from "The unknown camera": "On the seven benchmarks the unknown camera accounts for part of the error: with the true camera MoGe-2's size error falls from .141 to .092. [E] On RELLIS-3D it rises, from .234 to .479. [P] On photos seen before, the errors of the two lines rise and fall together from place to place on NYUv2, KITTI, iBims-1 and DDAD, without the camera and with it. On DIODE with the camera they do not (c_place −.52 [−.78, −.15]). [E]"

### 8. Wrong
**Where:** Line 328: "The rule for the trained network was changed several times before its score, as described in section 5.4."; line 242: "under the first version of the rule the network would have passed"

**Problem:** Section 5.4 describes one change only. The others are nowhere in the paper (FINAL_REPORT 6.8, late changes 1 to 4). The version it would have passed is Amendment 1, which was not the first.

**Fix:** Line 328: "**Changed conditions.** Before its score was read, the rule for the trained network changed: the family bar went from 4 of 5 to 6 of 7 to 5 of 6, with one simulated family taken out of the count; the comparison with one constant was added, later with a second version of the constant; and the benchmark photos were prepared like the training photos. Two of the three runs were started before the winning setting had been chosen." Line 242: "under an earlier version of the rule (6 of 7 families and 8% on the benchmarks) the network would have passed".

### 9. Misleading
**Where:** Line 24, the whole abstract

**Problem:** It hides what weakens each result. (1) "With the camera unknown" is in the registered claim but not here. (2) Both lines start from DINO encoders, and all eight real training sets of MoGe-2 are in both Uni models' lists. (3) The cut has no reference. (4) The claim needs both sets. (5) 16.5% rests on 70 places, and the gain over the best single model there is open. (6) The model that got the constant is not named, and the constant hurts with the true camera. (7) "Beat" for a network that failed its test; FINAL_REPORT section 9 allows 11.1% only with the rest of the sentence. (8) "They are known to fail on the same benchmark photos" is stronger than [1], where at least 6 of 12 models fail together on 7.8% of photos.

**Fix:** New abstract (ending B): "Models that predict metric depth from one photo now get the shape of a scene mostly right and its size often wrong. Their failures are known to fall partly on the same benchmark photos. We ask how much of the signed *size* error two separately developed lines of models (MoGe: MoGe-2 and MetricAnything; Uni: UniDepthV2-L and UniK3D-L) share from place to place, and what that costs when their predictions are averaged. Both lines start from the same kind of image encoder and share all real training sets of MoGe-2, so we expected some sharing. We test it with the camera unknown, on two sets of places with laser depth that the model papers we could read do not name, with a rule that was fixed before any model saw a photo. On {{SET_PASS}} ({{N_PASS}} {{places / capture groups}}) c is {{C_PASS}}, so the root mean square error of the average is {{GAIN_PASS}}% below the pooled error of the two lines, not the 29% expected of unrelated errors with zero mean; on {{SET_OPEN}} ({{N_OPEN}}, c = {{C_OPEN}}) this {{OUTCOME_OPEN}}, so the claim as registered, which needed both sets, is not shown. [F] On 70 other places from three data sets that were new to us, a fixed average of four public models had 16.5% [5.2, 27.6] less size error than the model we had named in advance [F]; over the best single model there the gain was 8.1% [−8.2, 21.1]. [P] We also suggest a control for reports of progress: on seven common benchmarks, with the camera unknown, moving every prediction of MoGe-2 4% farther, a number fitted on other photos, cuts its average size error by 7.6% [5.0, 10.4]. With the true camera the same step makes it worse. [E] A size network that we trained failed its test: it had 11.1% [7.3, 14.9] less size error than MoGe-2, mostly because of one benchmark, but its gain over that one constant was 3.8% [−1.3, 8.4]. [E] Averaging is a known technique, and we claim no new method." Put the first five sentences into P1 of PAPER_ENDINGS.md as well.

### 10. Misleading
**Where:** Lines 44, 141, 173-181 and Appendix B line 401: "It holds on {{SET_PASS}}", "open on {{SET_OPEN}}", "the test {{OUTCOME_OPEN}}" ("was not shown" or "could not be read"); reports/PAPER_ENDINGS.md

**Problem:** The plan passes only if all three conditions hold in BOTH sets, and in this ending the registered claim is not shown. No printed sentence says so. Filled in, "the test was not shown" is wrong in sense. The true-camera result, which the plan prints beside the main one, has no visible slot. PAPER_ENDINGS.md now has full texts for all endings (it appeared during this review and is not committed). It repairs the slot wording and the true-camera line, but not the points above.

**Fix:** Replace lines 24 (middle), 44, 173-181 and 339 by ending B of PAPER_ENDINGS.md, so that only one version exists, after these changes there: (1) in ending B add "With the camera unknown" and "The claim we had registered needed both sets, so it is not shown as a whole."; (2) the reference of the cut, as in point 1; (3) the new P1 and P3. Line 141, first sentence: "The claim passes only if all three conditions hold in both sets." Last: "Anything else is “not shown”. A set is not read if over 5% of its places lack a prediction from one of the four models. With fewer than 60 capture groups or 30 map cells the test is not run. If conditions 1 and 2 hold and 3 fails, that is not a pass: we then report that the lines agree from place to place and what averaging still brings." Title, by D42: "How Much Size Error Do Two Lines of Metric Depth Models Share?" plus the subtitle of the ending. Commit PAPER_ENDINGS.md before registration.

### 11. Misleading
**Where:** Table 4, lines 208-222: "The two lines of the main test on five benchmarks"; the comment names only ETH3D, HAMMER and FIORD

**Problem:** Five of ten exposed sets are left out, and the printed text does not say so. ZEDD (46 places) and RELLIS-3D (20 places, as many as DIODE) are not even named in the comment. RELLIS-3D is the second set that would refute the claim. The table also hides that the average rarely beats the better line. Recounted twice (referee and I, own code): it is worse on 9 of 10 sets, clearly so only on iBims-1, with the better line picked in hindsight. In its favour: over the ten sets the average has .131, the MoGe line .145 and the Uni line .163. So averaging is a protection for someone who does not know which line is better.

**Fix:** Print all ten sets and one more column. Caption: "Table 4. The two lines of the main test on the ten exposed sets, unknown camera. [E, P] Last column: cut in root mean square error of the average against the better of the two lines; the better line is known only afterwards."
iBims-1 (100) | −.058 | −.007 | .69 [.44, .81] | .73 [.47, .82] | −27.6 [−37.9, −15.3]
DDAD (50) | −.024 | −.045 | .61 [.46, .71] | .50 [.30, .63] | −8.5 [−26.6, 6.6]
HAMMER (7) | +.051 | +.228 | .60 [−.41, .88] | .77 [−.07, .95] | −16.2 [−49.5, 15.4]
FIORD (4) | −.079 | −.082 | .60 [−.51, .73] | .41 [−.85, .98] | −31.5 [−59.7, 41.6]
ZEDD (46) | −.295 | −.016 | .55 [.37, .72] | .71 [.57, .86] | −2.0 [−28.3, 13.8]
NYUv2 (157) | −.003 | +.076 | .40 [.23, .52] | .77 [.69, .84] | −8.2 [−18.6, 1.4]
DIODE (20) | −.113 | −.041 | .30 [−.10, .69] | .14 [−.19, .47] | 13.1 [−7.7, 27.1]
ETH3D (10) | −.004 | +.105 | .09 [−.51, .66] | .20 [−.52, .69] | −16.8 [−104.6, 21.3]
RELLIS-3D (20) | −.036 | +.151 | −.24 [−.48, −.03] | .35 [−.13, .83] | −25.2 [−104.2, 20.8]
KITTI (28) | −.128 | +.047 | −.32 [−.71, −.03] | .69 [.31, .81] | −3.3 [−51.1, 43.7]
Add: "Averaging protects a user who does not know which line is better. It beat the better line only on DIODE, and not clearly." Line 222, "Averaging then gains a lot" becomes "The average then lies far below the pooled error (42%), but it is not better than the Uni line alone". My script: /private/tmp/claude-501/s/926784174036/scratchpad/paper_merge/m1.py. Commit a script before printing the last column.

### 12. Misleading
**Where:** Line 83: "Sharing an image encoder does not count, because then all of them would be one line."; line 93: "they share public training sets; all five models list Argoverse 2 and ARKitScenes"

**Problem:** The reason given is the wish to have two lines. The overlap is understated: I checked the lists in the papers, and all eight real training sets of MoGe-2 are among UniDepthV2's 23 and UniK3D's 26. A referee will raise this first. The project has evidence and does not use it: models of different lines with the same encoder family do not err more alike. My recount, seven benchmarks, unknown camera: .44 (12 pairs) against .47 (11 pairs); true camera .47 against .43.

**Fix:** Line 83: "We do not count a shared image encoder. This is a choice: with it, the four models of the main test would be one line. On the seven benchmarks, models of different lines that start from the same encoder family did not err more alike than models that start from different ones (mean correlation .44 over 12 pairs, .47 over 11 pairs). [E]" (commit a script first; mine: .../paper_merge/m3.py)
Line 93: "Lines are not unrelated either. The four models of the main test start from DINO image encoders. All eight real training sets of MoGe-2 (A2D2, Argoverse 2, ARKitScenes, BlendedMVS, MegaDepth, ScanNet++, Taskonomy, Waymo) are also in the lists of UniDepthV2 and UniK3D, and MetricAnything starts from MoGe-2's weights. Some shared error is therefore to be expected; the question is how much. We never call the lines independent, and a shared error may come from the photo, from the shared training data or from the shared encoders." Delete {{WHY_SHARED}} here; if it is ever filled, it goes to the end of 5.3 and begins "This is a description on photos seen before and does not show a cause." {{OBJECT_SWAP}} (line 304) gets the same opening.

### 13. Misleading
**Where:** Line 143: "both sets passed in about 1 of 5 runs"; lines 24, 38, 175 and 339, which put the 29% beside the result

**Problem:** The reader is not told that at least one set holds in .19 + .22 + .29 = .70 of the redraws (.58 at a bound of .025), so one passing set is the normal ending and weak evidence. He is not told how the conditions behave on known sets either. My recount, without ruler correction: they hold on 4 of 10 (NYUv2, iBims-1, DDAD, ZEDD), and KITTI and RELLIS-3D would refute the claim. The bar of .15 is low, and c and the cut are one number written twice.

**Fix:** Replace the last sentence of line 143: "We also knew that the test was hard to pass. We redrew exposed sets as if they were the new ones. At a ruler bound of .02 both sets passed in about 1 of 5 runs, at .025 in 1 of 10, and at least one set refuted the claim in about half of the runs. At least one set passed in 7 of 10 runs at .02, so one passing set alone is weak evidence. On the ten exposed sets as they are, without ruler correction, the three conditions hold on four (NYUv2, iBims-1, DDAD, ZEDD), and two (KITTI, RELLIS-3D) would refute the claim. [E, P]"
In 5.2 give c with its interval first and the conditions second, and add: "The cut follows from c by the formula of section 3.3 and is not a separate finding. The bar of .15 is low: it means a cut of 24% instead of 29%."

### 14. Misleading
**Where:** Line 113: "on {{N_RULER}} scenes that are never scored", "The three effects are combined", "The test corrects c with these bounds"; its comment; Appendix B line 403

**Problem:** Section 5 of the plan was replaced (D59). There are two bounds per set, τ_place and τ_total, used in different conditions. Wanderland has two effects, not three. The laser is also shifted in time. The second laser reaches only 40 m, while the test goes to 80 m. Ruler scenes are never scored, but many of their places are. The formulas are missing, so nobody can redo the test. The comment that the truck choice "waits for a ruling" is out of date.

**Fix:** From "We measure their size": "We measure these errors without any depth model, on scenes that are never scored, although many lie at places that are: 40 scenes in 26 capture groups (Wanderland) and 125 scenes in 26 places (trucks). We change one thing at a time and see how far the depth moves: a stricter filter against points seen through surfaces; the laser shifted, turned and timed to fit the edges in the photo; and, on trucks, a second laser up to 40 m. No second laser checks the truth beyond that. The effects are combined, places counting equally. We use two upper 95% bounds per set: τ_place, after the average of each effect over places is removed ({{TAU_PLACE_W}}, {{TAU_PLACE_T}}), and τ_total ({{TAU_TOTAL_W}}, {{TAU_TOTAL_T}}). With σ the root mean square of the line errors (without set averages for c_place), condition 1 of section 4.2 uses (√c_place − τ_place/σ)², zero if negative, and condition 3 uses c − τ_total²/σ². Condition 3 must also hold when all measured depths are moved by τ_total, nearer or farther, because a ruler that is off by the same amount everywhere would otherwise pass unnoticed. Distance bands with τ_place above .03 or fewer than 10 places were cut before the test: {{BANDS}}. Before any bound was known we had decided not to run the test, without a new decision by the owner of the project, if τ_total was above .025 in either set." Update line 127 if bands are cut.

### 15. Misleading
**Where:** Line 131: "Four of the five models learned, directly or through their starting weights, from another German driving set whose cameras come from the same maker."

**Problem:** The one model without it is FoundationGeo, which is in no condition. So ALL four models of the main test learned from that set (PROTOCOL.md section 11). I saw A2D2 in the training lists of MoGe-2, UniDepthV2 and UniK3D; MetricAnything starts from MoGe-2.

**Fix:** "All four models of the main test learned, directly or through their starting weights, from A2D2, a driving set from the same region of Germany with cameras from the same maker."

### 16. Misleading
**Where:** Line 171 and Table 1; line 45: "16.5% [5.2, 27.6]"; line 282: "We suggest showing a new model's gain in size beside two controls"

**Problem:** The paper does not apply its own two controls to its own headline gain. The data are on disk, and the average passes them against MetricAnything but not against every model. A side analysis fixed in advance is missing: without RELLIS-3D the gain is 14.8% [−.7, 29.3] (N047).

**Fix:** Add under Table 1: "In side analyses fixed in advance, the gain runs from 14.8% [−.7, 29.3] without RELLIS-3D to 19.3% [2.8, 36.2] without ZEDD. [F] Our own two controls (section 5.5): over MetricAnything plus one constant, .028, fitted on the seven benchmarks, the average gains 15.5% [4.1, 26.4]; with the true camera for both it gains 22.7% [17.4, 28.4] over MetricAnything. With the true camera UniDepthV2 alone is better than the average (by point value also UniK3D); for UniDepthV2 this comes from RELLIS-3D. [P]" Counted twice (referee and I, .../paper_merge/m2.py); commit a script first. Line 45, add: "It is not shown to beat the best single model there (8.1% [−8.2, 21.1]). [P]"

### 17. Misleading
**Where:** Line 277: "On our three later sets, UniK3D and UniDepthV2 stay ahead of MoGe-2 with the true camera. [P]"

**Problem:** The whole lead comes from RELLIS-3D, where the true camera doubles MoGe-2's own error. On ZEDD and FIORD alone I get UniK3D −17.2% [−45.5, 12.0] and UniDepthV2 −2.4% [−29.8, 21.2]; the numbers reader has the same values. "Stay" is also wrong for UniDepthV2, which was not clearly ahead without the camera (4.1% [−17.9, 22.1]).

**Fix:** "On our three later sets together, UniK3D (23.7% [12.9, 34.7]) and UniDepthV2 (37.5% [28.2, 46.6]) are ahead of MoGe-2 with the true camera. This comes from RELLIS-3D, where the true camera raises MoGe-2's own error from .234 to .479; on the other two sets neither is ahead. [P]" Commit the count without RELLIS-3D first.

### 18. Misleading
**Where:** Line 276: "five clearly beat plain MoGe-2 ..., and two of these five still clearly beat MoGe-2 plus the constant"; line 228: "this alone cuts its size error by 7.6%"; Table 7

**Problem:** The counts are right and allowed, but a count of intervals that cross 0 says little: the constant lowers the baseline by 7.9%, so every gain must shrink. Table 7 does not say how its rows were chosen; four large runs are left out, and none of them beats MoGe-2 clearly in any column. Section 5.4 does not say that the constant hurts on two sets until 5.5.

**Fix:** Line 276, add: "The five gains fall from 9 to 24% down to 1 to 17%." Line 277, after the first sentence: "Four of the five clear leads turn into small or clear losses; the largest Depth Pro 2 keeps 8.8% [−6.0, 21.0]." Line 228, add: "The effect runs from −8.6% on ETH3D to 19.7% on KITTI (Table 6). [E]" Under Table 7: "Left out: another MoGe-2 version, two sizes of MoGe-3 and Depth Pro; none beats MoGe-2 with an interval above 0 in any column. All 18 runs are listed in the supplement. [E]"

### 19. Misleading
**Where:** Table 3 and bullets, lines 187-204: "only four lines exist in our material", "there are seven lines", "Gain of the added line"

**Problem:** These lines are never named, and they are not those of section 3.2: the MoGe line here also holds MoGe-3, and a Depth Pro line is added whose older member has twice MoGe-2's error (.282 against .141). So row 1 is the mean over single lines, not a good single model. This is the corrected line table; LINES_SPEC.md says the first table stays the main one and both must be given. The same-line comparison was made after the results were known.

**Fix:** Add under Table 3: "Lines without the camera: MoGe (MoGe-2, MoGe-3, MetricAnything), Uni (UniDepthV2, UniK3D), FoundationGeo, Depth Pro (Depth Pro, Depth Pro 2). With the true camera also Metric3D v2, Depth Anything 3 and DepthVLM, and MetricAnything's depth-map model joins the MoGe line. Values are means over all choices of that many lines; in the same counting MetricAnything alone has .112. We had first counted FoundationGeo in the MoGe line. That gives three lines, and the second and third add 17.6% [14.7, 20.7] and 9.5% [7.2, 12.1]. The comparison of models of the same and of different lines was added after we had seen the results. [E]" Do not print the referee's ".115 ... about 12%": .115 uses another weighting. Cite Metric3D v2, Depth Anything 3 and DepthVLM.

### 20. Misleading
**Where:** Table 5, line 236: "Better than MoGe-2 at new places of at least 5 of 6 training families ... yes"; lines 230 and 255 ("new places")

**Problem:** Two known leaks are not told. 23 of 40 held-out Argoverse 2 drives pass within 30 m of a training frame, and the same posters hang in training and held-out ARKitScenes homes. Without them ARKitScenes gains only 1.9% [−11.3, 13.3]; if it had come out worse, the condition would fail. The condition looks at point values only. The text says seven families, the table six, without a reason. The family that got worse is not named.

**Fix:** Write "held-out places" in lines 236 and 255. Add under Table 5: "The seventh family, a driving simulator, has one check place and was not counted. The first condition used values without intervals. Hypersim got 41.9% [18.2, 75.3] worse, and for ARKitScenes the interval includes 0 (8.2% [−5.2, 19.3]). Two leaks are known: posters shared between homes in ARKitScenes, and 23 of 40 held-out Argoverse 2 drives within 30 m of a training frame. Without them it is still 5 of 6, but ARKitScenes then gains only 1.9% [−11.3, 13.3]. [E]"

### 21. Misleading
**Where:** Failures that are missing or hard to find: line 230 (5.4), Table 8 and line 300, Appendix A (lines 377-390), line 40

**Problem:** (1) The first, smaller network (40.1% worse) stands only in the appendix. (2) The larger network's loss on FIORD, 18.6% [.7, 30.2], is nowhere. (3) Table 8 leaves out the earlier versions, although the protocol wants them shown; two sources were repaired after their first pictures had been seen. The first inserted ruler broke the other limit, so the reason in line 300 fits the final version only. (4) The later search is missing: 65 more ideas, 3 tested by 13:00 that day. (5) The lens check (0 of 5 models) is missing. (6) The multi-view row does not say that ETH3D was a pass by the letter. (7) "Mostly new ways to combine existing predictions" fits the 33 tested ideas, not all 51.

**Fix:** Line 230, start: "A first, smaller network, trained on 849 places, was 40.1% [22.6, 58.1] worse than MoGe-2 (Appendix A). We then trained a larger one on 2,295 places from seven data families, with three random starts."
Line 254, add: "Outside the benchmarks it was 28.4% [20.8, 35.5] better on ZEDD and 18.6% [.7, 30.2] worse on FIORD. [P]"
Under Table 8: "The first and third source were repaired after we had seen their first pictures. Their first versions failed too (spread / correlation 1.76 / .23 and 2.87 / .56). An answer was needed for 50% of the photos, 30% for real objects. [E]" Line 300: "In their final versions the rulers made errors that move with those of the depth models".
Line 40, add: "A later, unregistered search wrote down 65 more; three of them had been tested when this was written." (update before submission)
Appendix A: row 1 "51 written ideas; the 33 tested ones mostly combine, weight or rescale existing predictions". Multi-view row: "Both halves of ETH3D reached 15%, a pass by the letter. Ruled not passed, because the plan had called ETH3D too small. Argoverse 2 got several times worse." New rows: "Do narrow lenses explain the errors with known camera? | No: 0 of 5 models | [E]"; "Later search, first three tests (blur with known aperture, sharp pixels, size without the data set's offset) | two rejected, one open | [E]"; "A test meant to tell missing from misread | Not built: on paper no outcome could have been used. Not counted as tested | –".

### 22. Misleading
**Where:** Line 322: "Small gains cannot be confirmed with today's open data. ... With the spreads that we measured between our average and single models, it needs 300 to 2,983. [E]"

**Problem:** The heading goes further than the numbers: 71 to 502 places can be within reach, and the paper itself uses 105 groups and 75 places. power.json covers only two single models. "Needs" hides that the factor 2.8 means a chance of about 80%. The spreads come from the photos of Table 1 after scoring, so the mark is [P].

**Fix:** "**Small gains need many places.** To find a 5% gain in about 80% of tests takes about 71 to 502 separate places if results vary moderately between places (an assumption). With the spreads that we measured on the photos of Table 1 between our average and two single models, MetricAnything and UniK3D, it takes 300 to 2,983. [P]"

### 23. Misleading
**Where:** Section 6, "Departures from our own rules", lines 326-329

**Problem:** Scenes that were dropped or withdrawn are told nowhere in print (D49, D55, D57), and neither is the late commit of the code behind the first comparison of the 18 runs with the constant (D47).

**Fix:** Add two bullets: "**Scenes that left the list before any model saw them.** Three truck places, because a format check had read their laser and compared it with the photo; one Wanderland scene, because we had opened it; and one capture group shot 12.6 minutes after it. Our first choice of 60 truck scenes for the ruler error was withdrawn before any measurement, because 36 of them lay at one spot. The 40 Wanderland ruler scenes are not scored, but they lie in 26 capture groups that also hold scored scenes." "**Late commit.** The reviewed program that first compared the 18 published runs with one constant was committed only after its score."

### 24. Misleading
**Where:** Line 280: "The run on the new places therefore also gives this table there, without a pass mark"

**Problem:** It promises Table 7. The plan (section 9a) has no Depth Pro 2 L, and the largest one is open and needs a licence that only the owner can accept. Results are per set, never averaged, and printed three times. It is no second test of the constant.

**Fix:** "The run on the new places therefore also reports, for each set and without a condition, the same comparison for MoGe-2 plus the constant, MetricAnything, FoundationGeo-1.1, UniK3D-L and UniDepthV2-L: as measured, and with all measured depths moved nearer and farther by the ruler's bound. The largest Depth Pro 2 {{is / is not}} included. This is no new test of the trained network, and Tables 5 to 7 use the same constant on the same photos, so they are not separate evidence. {{CONTROLS_NEW}}"

### 25. Misleading
**Where:** Lines 34-40: "If another model gets the size right from the same photo, the information was there."; "they fall on the same photos, mostly concern size, and mostly point in the same direction [1]"; "over all photos, not only on failures" as left open; "one reason came back again and again: the error that is left is shared"

**Problem:** The first sentence says "the metres are there" in other words, which the K46 ruling forbids; a model can be right by luck or because it knows the place. The second is too strong for [1]. The third contradicts line 55: section 6.2 of [1] already splits the signed size error of 12 models on eight sequences and says that most models err the same way on the same scene. The fourth drops the second half of the report's sentence ("Other failures had other causes").

**Fix:** "If another model gets the size right from the same photo, the photo did not force the error, unless that model was right by luck or knew the place. If all models are wrong in the same direction, the information may be missing, or all of them may misread it alike. It is already known that the failures of such models are partly shared: some photos defeat many models, most failures concern size, and on two data sets most failing models err in the same direction [1]."
First bullet: "how strongly the *amount and sign* of the size error agree on ordinary photos, beyond the eight laboratory sequences studied in [1];"
Line 40: "... because one reason came back: part of the error that is left is shared between models, between views, and with rulers measured through the models. Other failures had other causes, such as noisy comparisons and overfitting. [E]"
Line 30, after "of this kind": "(a failure is a photo with fewer than half of its pixels within a factor of 1.25 of the truth)".

### 26. Misleading
**Where:** Section 2: line 55 "On eight video sequences"; line 57 "left them highly correlated [3]"; line 63 "taking it from a retrieved reference photo made MoGe-2 worse in [20]"; line 65

**Problem:** I read the source texts. [1]: the sequences show a flat or zigzag board in a laboratory, and the split is 84 / 7 / 10%. [3]: half of the finding is missing, namely that a different pipeline had an error correlation of about .3 and that averaging the two helped, so shared error was no wall there. [20], Table S2: MoGe-2 falls from 62.63 to 48.70 only with references from other data sets; with a mixed bank it is 63.47. Close work is missing: Eigen et al. (scale against structure), error consistency, Kubota and Fukiage (69 depth models), and shared components.

**Fix:** Line 55: "On eight laboratory sequences of a flat or zigzag board, the sequence explains 84% of the variation in signed size error, the model 7% and the interaction 10%."
Line 57: "and changing the architecture, the random start, the loss, the training data or the pretraining left the errors of two models correlated at .77 or more. Only a different pipeline, a network that reads the video directly, erred differently (about .3), and a weighted average of the two was better than either [3]."
Line 63: "taking it from one retrieved reference photo of another data set lowered MoGe-2's share of pixels within a factor of 1.25 from 62.6 to 48.7% in [20]; with a mixed bank of references it changed little (63.5%)."
New text in section 2: "Eigen et al. [arXiv 1406.2283] found that replacing the average log depth by the true one removed about 20% of the error. Whether models fail on the same inputs has been studied in classification as error consistency [Geirhos et al., arXiv 2006.16736]. For depth, Kubota and Fukiage [arXiv 2512.08163] compared the error patterns of 69 models after aligning scale and shift: models group partly by training set, and accurate models lie close together despite different designs. They remove the size error; we study it. Shared training data make outcomes more alike [Bommasani et al., arXiv 2211.13972], and language models with the same architecture or provider tend to err alike [Kim et al., arXiv 2506.07962]." Climate: add Pennell and Reichler, On the Effective Number of Climate Models, Journal of Climate 24(9), 2358-2367, 2011 (full text not read). c appears to be the identity coefficient of Zegers and ten Berge (Psychometrika 50(1), 17-24, 1985); open the paper before citing it.

### 27. Misleading
**Where:** Lines 6-8 and the marks [E], [F], [P] in lines 24, 143, 222, 278, 290

**Problem:** The marks are explained only in a hidden comment, although the abstract uses them. The definitions overlap: ZEDD, RELLIS-3D and FIORD fit both [E] and [P]. So RELLIS-3D in line 222, the ten sets in line 278, Table 8 (30 of its 100 photos) and the redraws in line 143 carry only [E].

**Fix:** Print a box after the abstract: "Marks. [F]: photos we had not used before, rule fixed first, scored once. [P]: rests wholly or partly on photos of an [F] test, computed after its score was known; description only. [E]: photos used before or public benchmarks; it can reject an idea, never establish one." Then: line 143 [E, P]; line 222 "on DIODE [E], and on RELLIS-3D with c_place = .35 [−.13, .83] [P], the place part is open"; line 278 "on all ten exposed sets, clearly so on seven. [E, P]"; Table 8 [E, P]. Give the main-test sentences [F].

### 28. Misleading
**Where:** Headings: line 154 "Part of the size error can be removed", line 187 "A relative adds less than a new line", line 226 "One constant is a strong opponent"

**Problem:** They state general findings, but all three rest on exposed photos, which by line 319 can establish nothing.

**Fix:** "5.1 On seven benchmarks, part of the size error can be removed"; "5.3 On seven benchmarks, a relative adds less than a new line"; "5.4 On seven benchmarks, one constant is a strong opponent".

### 29. Misleading
**Where:** Line 331: "Language-model agents planned the study, wrote the code, ran the tests and checked each other's results"

**Problem:** The text itself was written by such an agent (line 2). The printed text leaves that out.

**Fix:** "Language-model agents planned the study, wrote the code, ran the tests, checked each other's results and wrote this text, on a mission set by one person."

### 30. Unclear
**Where:** References, lines 351-371, entries marked "check"

**Problem:** I read titles and authors from arXiv's own records. One is wrong: [17] is not "K. Dana" but Alexandra Dana. [11] has a cut title. Others lack authors or full titles. [8] I did not check.

**Fix:** [5] D. Wood, T. Mu, A. Webb, H. Reeve, M. Luján, G. Brown. A Unified Theory of Diversity in Ensemble Learning. arXiv 2301.03962.
[6] G. He, L. Jin, P. P. Srinivasan, H. Averbuch-Elor, W.-C. Ma, G. Kopanas, N. Snavely, A. Holynski, J. T. Barron, P. Henzler, D. Verbin. Title as printed.
[7] L. Yang, Y. Zhang, Z. Liu, Z. Song, K. Wu, Y. Gao, J. Su, Y. Li. UniMetric: Universal Metric Scale Recovery for Visual Geometry Foundation Models. arXiv 2610.16945.
[10] R. Wang, S. Xu, Y. Dong, Y. Deng, J. Xiang, Z. Lv, G. Sun, X. Tong, J. Yang. MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details. arXiv 2507.02546.
[11] B. Ma, J. Yang, D. Di, X. Zhang, J. Cui, H. Li, Y. Xie, W. Chen. MetricAnything: Scaling Metric Depth Pretraining with Noisy Heterogeneous Sources. ECCV 2026, arXiv 2601.22054.
[13] L. Piccinelli, C. Sakaridis, Y.-H. Yang, M. Segu, S. Li, W. Abbeloos, L. Van Gool. UniDepthV2: Universal Monocular Metric Depth Estimation Made Simpler. arXiv 2502.20110.
[14] L. Piccinelli, C. Sakaridis, M. Segu, Y.-H. Yang, S. Li, W. Abbeloos, L. Van Gool. UniK3D: Universal Camera Monocular 3D Estimation. arXiv 2503.16591.
[15] X. Liu, J. Li, Y. Deng, R. Chen, Y. Zhang, Y. Ma, L. Guo, Y. Li, J. Zhang, C. Feng. Title as printed. CVPR 2026.
[16] F. Fent, F. Kuttenreich, F. Ruch, F. Rizwin, S. Juergens, L. Lechermann, C. Nissler, A. Perl, U. Voll, M. Yan, M. Lienkamp. Title as printed. NeurIPS 2024 Datasets and Benchmarks.
[17] A. Dana, N. Carmel, A. Shomer, O. Manela, T. Peleg. Do More With What You Have: Transferring Depth-Scale from Labeled to Unlabeled Domains. arXiv 2303.07662.
[18] X. Xiong, A. Dunn Beltran, J. Choi, S. K. McGill, M. Niethammer, R. Sengupta. Understanding Model Behavior in Monocular Polyp Sizing. arXiv 2605.20461.
[19] K. Wang, K. Zheng, W. Hu, Y. Shi, C. Guo, J. Wu. Title as printed. arXiv 2612.03132.
[20] Z. Xiao, S. Zhao, Y. Xiu. ContextDepth: Boosting Metric Depth Estimation via Richer Context. arXiv 2612.15290.

### 31. Unclear
**Where:** Numbers that seem to disagree: MoGe-2 .146 (line 156) and .141 (line 343); the constant 7.6% (line 228) and 7.9% (Table 7); ETH3D −8.6 (Table 6) and −6.7 (line 278); NYUv2 −8.1 and −8.2

**Problem:** All are right. The reasons (photos or places equal; our run or the published run of MoGe-2) stand only in a comment.

**Fix:** Print under Table 7: "MoGe-2's average error is .146 when photos count equally within a set (section 5.1) and .141 when places do (sections 5.4 and 5.5). Tables 5 and 6 use our own run of MoGe-2, Table 7 the published one. That is why the same constant gives 7.6% there and 7.9% here." Line 278: "ETH3D (−6.7% [−22.0, 10.0], so open there)".

### 32. Unclear
**Where:** Terms used before they are explained, or never: "true / known / unknown camera", "place", "exposed", "weights", "image encoder", "registered round", "pass mark" next to "conditions" (4.2), "idea log ... looks at the judging half" (line 390); line 148 "338 photos from 70 places"

**Problem:** A reader outside the project cannot follow. "Place" matters most: in Wanderland it is a 60-minute capture group without a published location, and in RELLIS-3D a block of time on one campus.

**Fix:** Add to 3.1: "A place is the smallest unit that we treat as separate: a room, a drive or a scene. Where no location is published we use blocks of time. *Unknown camera* means that the model gets only the photo; *true camera* means that it also gets the true focal length, which says how strongly the lens magnifies. We call photos *exposed* if we, or probably the model builders, had used them before." Add to 3.2: "The image encoder is the part of a network that turns the photo into features; the weights are its trained numbers." Line 40: "in one round whose reject rules were written before the tests". Line 148: "338 photos from 70 units (46 scenes, 20 blocks of time on one campus, 4 scenes on another)". Use "conditions" everywhere. Line 390: "We looked 279 times at the half of the screening photos that was kept for judging; 147 of these looks were checks by a second agent."

### 33. Unclear
**Where:** Section 4.1, lines 121-131

**Problem:** Facts of the plan are missing: number of photos, how scenes are averaged, which Wanderland files are used, what is masked.

**Fix:** Add: "Each Wanderland scene gives three photos, cut from the raw fisheye files, and scenes are averaged inside a capture group. Each truck place gives two photos, one per front camera. People and vehicles are masked in Wanderland, and the truck's own cabin and trailer on the road."

### 34. Unclear
**Where:** Line 282: "The first costs one line."; line 306: "What is missing from a photo?"

**Problem:** "Line" is the paper's word for a family of models. The heading in 306 suggests that something is missing, which the K46 ruling does not allow, and .067 and .056 mean nothing to an outsider.

**Fix:** Line 282: "The first costs one extra row in a table." Line 306, heading: "**An upper bound on what a photo may lack.**" After the numbers: "that is about 7% and 6% in size".

### 35. Unclear
**Where:** Line 47: "A record of what did not work, with the rules we had set before." (contribution 4); section 5.6 and Appendix A

**Problem:** This splits the paper into three stories, and none gets enough room. The record is honest and must stay readable, but it is not a contribution of the same kind.

**Fix:** Delete contribution 4 from the list. Move Table 8 and Appendix A to the supplement and keep in 5.4: "A smaller network, sharing size over views, and three other sources of size did not pass their tests either; all are in the supplement, with the rules we had set before. [E]" Use the space for the new column of Table 4 and the shared training data. If the ending is D1, D2 or E, keep 5.6 in the main text. This is my judgment, not an error.

### 36. Unclear
**Where:** Outside the draft: D58 point 4, NUMBERS.md N023, FINAL_REPORT.md section 6.2 ("−9.6% on average over 171 pairs") against line 206 ("about 9.5% worse")

**Problem:** The draft is right. From a_dimed.json, 33 × −7.924 and 138 × −9.936, and also 40 × −9.607 and 131 × −9.529, both give −9.548. D58 says that −9.6 stands.

**Fix:** Keep 9.5 in the draft. Add a dated correction to DECISIONS.md, N023 and FINAL_REPORT.md section 6.2: "−9.548, so −9.5".

## Recounted, and points rejected
Recounted by me from stored per-photo errors with my own code, unless another source is named (locked ETH3D rows skipped by name before parsing):
- Both lines on all ten exposed sets: c, c_place, rank correlation, cut against the pooled error, against each line and against the better line. The referee's values hold.
- Table 1: 16.5% [5.4, 27.5], 14.8% without RELLIS-3D, 8.1% over UniK3D. Also the two controls and the true-camera leads.
- Section 5.1: 22.7, 15.6 and 12.8%, and 33.3% in 5.5. The five models of section 3.2 give .100.
- One constant on the published run: 7.9%.
- Correlations with the same and with a different encoder.
- The worked example and the pair average of −9.548.
- The four common-origin values: I reran the numbers reader's script and did not write a second one.
- References: titles and authors from arXiv's records. Claims about [1], [3], [20], Eigen et al., Kubota and Fukiage, and the training lists of MoGe-2, UniDepthV2 and UniK3D: read in saved page texts.

Rejected or changed:
1. Referee, Table 3: "MetricAnything alone has .115, so four lines gain about 12%". Rejected. .115 counts photos equally. In Table 3's own counting it is .112, and the gain is about 10%.
2. Referee, line 156: put the 15.6% before the 22.7%. Rejected. 22.7% is the comparison fixed beforehand and stays first; the harder numbers follow in the same paragraph.
3. Referee: print an interval for the constant with the seven data sets redrawn. Not for print. I get about [.1, 14.0] on the published run, he got [−.2, 13.5], but seven chosen benchmarks are not a random draw. The sentence "data sets are kept fixed" and the range are enough.
4. Numbers reader, wording for line 206 ("gain 1.1 points less [−3.6, .8 points when signed as a change]"): not readable, rewritten. His −3.0 is right but needs a committed script.
5. Wording reader: the 5.1 intervals are "probably too narrow". Not supported for the pooling of NYUv2 and DDAD, which hardly moves them. The wrong sentence in line 79 must still go.
6. Wording reader: line 322 is "wrong". Lowered to misleading. The report says the same about sets still unopened; only the heading goes too far.
7. Wording reader: the other endings exist "only as fragments". Overtaken by reports/PAPER_ENDINGS.md. It still has to be corrected and committed.
8. Referee: the missing authors are "wrong". Lowered. Only the name in [17] is an error.
9. Referee: delete the record of failures as a contribution. Accepted only as a move to the supplement, with one sentence kept, and not for the endings in which the main test fails.
10. Numbers reader: say in print that pooling moves the interval ends by at most .4 points. Not before a script is committed; my draws moved some ends by up to .7, which includes random noise.
11. Wording reader: the odds and the bar need new wording to match the plan. The printed odds (1 in 5, 1 in 10, about half) already agree with it; I only added the missing "at least one set" and the result on known sets.

The draft follows the plan in its core: the three conditions, refutation at .25, one run, lines, FoundationGeo in no condition. The locked-photo lapse is told as in FINAL_REPORT fault 9.

## Not checked
- The odds of the endings were not simulated again. They were computed with 78 truck places, not 75.
- Not recomputed by me: Table 3 beyond its first and last row, Table 5, the slopes, Table 7 beyond the constant's row, and Table 8. I compared them with the project's files. The numbers reader recomputed them.
- No depth model was run. No photo, laser or depth file was opened. The cluster was not used. No repository file and no git state was changed.
- New numbers in my fixes need a committed script and a row in NUMBERS.md before printing: the last column of Table 4, the two controls under Table 1, the encoder correlations, the conditions on known sets, and MetricAnything's .112. My scripts m1.py to m4.py are in /private/tmp/claude-501/s/926784174036/scratchpad/paper_merge/ (temporary folder).
- Not opened: the full texts of Knutti et al. and of Pennell and Reichler, and Zegers and ten Berge; that c is their coefficient is likely, not confirmed. Metric from Human [8] was not looked up. Of Bommasani et al. and Kim et al. I read only a summary of the abstracts.
- That UniK3D's encoder is DINOv2 rests on its citation. MetricAnything's training list was not opened.
- That no earlier work averages metric depth models and measures their shared size error rests on the readers' limited searches. I did not repeat them.
- reports/PAPER_ENDINGS.md was read only for faults that also touch the draft. It was not reviewed line by line.
- Note, not a request: a third line with another encoder and other training data would be the real test of the shared-origin objection.
