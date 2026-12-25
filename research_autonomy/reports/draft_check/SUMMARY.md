# Draft check: what to correct, merged from six checks

2026-12-23, about 21:45 EST. One merging agent, read only. Draft = `reports/PAPER_DRAFT.md` (16:10), endings = `reports/PAPER_ENDINGS.md` (19:15), plan = `experiments/X6_claim1/PROTOCOL.md`. "l." = line.
The main test has not run and the plan is not registered, so all of this can still be changed. Draft, endings and plan were not edited.

**How sure.** [R] = I computed it again myself. [S] = I read the record, the code or the source myself. [C] = only a checker says so; I did not check it.

**In short.** The printed numbers mostly agree with their records. Two are the exception: the 9.5% (A5) and one interval end (A17). The other faults are wording, missing facts, and one missing ending. Three things need a decision of the lead before registration: A1, A3 and B1.

---

## A. Corrections ready to put in, by weight

### Must be settled before registration

**A1. No ending fits the present halt.** [S] The laser lay wrong on 7 of 9 trial photos (D102). If no fault is found, nothing is measured (plan, l. 104). None of the nine causes in slot WHY says this (endings l. 58), nor does the row "No run" (plan l. 156).
- Add to WHY: "the laser did not lie in the right place on 7 of our 9 trial photos, and we found no fault that our rules allowed us to repair". Add the same cause to the plan's row "No run".
- Three texts of ending E would then be untrue. For this cause use:

| Where in ending E | Old | New |
|---|---|---|
| Contribution 1 | "and a check of the depth ruler that uses no depth model" | "and a planned check of the depth ruler that uses no depth model" |
| 5.2 | "We therefore measured it first, on scenes that would never be scored (Table 2). Its see-through part was also read from the laser of the places to be scored, without any model. [F]" | "We planned to measure it first, on scenes that would never be scored. We did not get that far, because the laser already lay in the wrong place on 7 of 9 trial photos." |
| Table 2 | ruler errors | left out |

- `code/endings_test.py` l. 155 demands exactly nine causes and must be changed too.
- The abstract of E can reach 2,592 characters (`code/endings_test.out.txt`); arXiv takes 1,920. With several causes, let it name the first one and "and other reasons (section 5.2)".

**A2. If the fault is repaired, the paper must tell it.** [S: D102, plan l. 104] Add to S6: "Before anything was measured, the laser was drawn on nine photos of four scenes that are never scored. Two readers, who did not see each other's answers, found it in the wrong place on seven. {{CAUSE}} {{REPAIR}} {{SECOND_DRY_RUN}}"

**A3. The 75 truck places come from 28 recordings.** [R] Up to 8 come from one recording, only 4 of the 55 map cells hold more than one recording, and 51 places have a neighbour under 5 km away in another cell. Neither draft nor plan says so.
- Old (l. 132): "{{N_TRUCK_PLACES}} places over 1 km apart, in {{N_TRUCK_CELLS}} map cells of 5 × 5 km"
- New: the same, plus "from {{N_TRUCK_RECORDINGS}} recordings" (today 28).
- Lead decides: a reported-only row "whole recordings drawn". The plan has such a row for Wanderland (whole days), not for the trucks.

**A4. The abstract says more than is true about the rule.** Draft l. 19, endings l. 91.
- Old: "by a rule fixed before any model saw a photo"
- New: "by a rule fixed before any depth model ran" (short on purpose, see "Length" below)
- Why: section 4.1 itself says we cannot prove that no model saw these places, and masks from a detector are made for all photos before registration (plan, l. 47 and 109). [S]

**Length: the abstract edits only fit together.** [R] The longest abstract (ending D1) has 1,919 of 1,920 characters today, and no checker had looked at this. I put the edits below into a scratch copy of draft and endings and ran `code/endings_test.py` there: it ends with "ok", D1 has 1,914 at most, C with the warning of A28 has 1,899.

| Old | New |
|---|---|
| "Both start from the same kind of image encoder and share training data." | "They share training data and a kind of image encoder." |
| "by a rule fixed before any model saw a photo" | "by a rule fixed before any depth model ran" |
| "about 0 for unrelated errors." | "about 0 for such unrelated errors." |
| "On 70 other places new to us, a fixed average" | "On 338 other photos new to us, a fixed average" |
| "by 7.6% [5.0, 10.4] with the camera unknown and raises it with the true one." | "by 7.9% [5.4, 10.7] with the camera unknown and raises it by 15.3% with the true one." |

The place part in the abstract (B2) was not in this test. It adds about 25 characters per set, so ending C would need another cut.

### Wrong statements

**A5. "An arbitrary pair is on average about 9.5% worse than its better member"** (l. 219, N023). [S] The code (`experiments/R2/a_dimed.py`, `np.minimum`) picks the better member again on every data set, in hindsight. That is not the "gain" of section 3.1. The pool also holds eight small sizes and the old Depth Pro. By the paper's own gain a checker finds .2% worse, with 95 of 171 pairs ahead of their better member. [C]
- New: "A user should look for a second model of similar accuracy whose errors differ. [E]" Delete the number. The effects of common origin in S3 use the same measure; say so there.

**A6. "None that uses one constant, fitted on other data, as a control for general depth models"** (l. 67, contribution 3 l. 49). [S, arXiv 2410.02924v2 through a reading tool] RSA has the row "Global": one scale and shift for all photos, fitted on NYUv2 and tested on SUN RGB-D, fitted on KITTI and tested on DDAD. Its models give no metres by themselves.
- New (l. 67): "For models without metric size, one scale and shift fitted on another data set is a known baseline [RSA]. We did not find such a control for models that already predict metres."
- New (l. 49): "we did not find the first for models that already predict metres".

**A7. The closest paper [1] is told incompletely** (l. 59). [S, arXiv 2611.20518 through a reading tool]
- Old: "With known camera, at least 6 of their 12 models fail on 7.8% of the photos, and on these photos 99.5% (HAMMER) and 82% (DIODE) of the failing models err in the same direction."
- New: "With known camera, at least 6 of their 12 models fail on 7.8% of the photos (data sets counted equally); 394 of these 408 photos come from HAMMER and DIODE. Merged into six model families, shared failures still hold for 6.4%. On these photos 99.5% (HAMMER) and 82% (DIODE) of the failing models err in the same direction. Without the camera, three of their four MoGe-type models still fail often on HAMMER, but in both directions."

**A8. "On the other two sets neither is ahead"** (l. 276). [R] UniDepthV2-L is ahead on ZEDD (10.4% [-18.6, 33.8], not clearly) and behind on FIORD (-54.1% [-95.0, -.8]).
- New: "over the other two sets together neither is ahead (UniK3D −17.2% [−46.1, 11.0], UniDepthV2 −2.4% [−28.5, 21.2])" (N318, N319).

**A9. "On DIODE [E] and RELLIS-3D [P] the place part is open"** (l. 239). [S, Table 4] New: "the place part is open on four sets: DIODE, ETH3D [E], RELLIS-3D and FIORD [P]".

**A10. The ruler, section 3.4** (l. 119, 121). [S, plan l. 63 and 210]
- Old: "τ_place, after the average of each effect over places is removed". New: "τ_place, after the averages of the edge fit and of the second laser are removed; nothing is removed from the see-through part".
- Old: "We change one thing at a time and see how far the depth moves: a stricter filter against points seen through surfaces; the laser shifted ..." New: "Three parts are measured. (a) How many cells a stricter filter against points seen through surfaces changes, turned into a limit on how far they could pull the median. (b) How far the depth moves when the laser is shifted, turned and timed to fit the edges in the photo. (c) On trucks, how far a second laser differs, up to 40 m."

**A11. The size error in the main test** (l. 75 to 77). [S, plan l. 49] Add: "In the test of section 4 the median runs over a grid of 48 × 36 cells, with the nearest laser point in each; a photo needs truth in 10% of its cells."

**A12. What counts as a place** (l. 81, 83, 449). [S, `code/c1_score.py` `site()`, `CLAIM2_RULING.md`] Add: "NYUv2 uses blocks of 8 photo numbers and DDAD blocks of 80 frame numbers, never checked against the real rooms and drives. On iBims-1 every photo is its own place everywhere." In l. 83 and l. 449 take iBims-1 out of the exceptions.

**A13. "A later, unregistered search"** (l. 53). [R, ledger: 22 of the 23 rows named X are marked registered; only X7.CAMERA is not] New: "A later search, not in the first plan, wrote down {{N_LATER_IDEAS}} more and tested {{N_LATER_TESTED}}; all but one of its tests had their rules fixed first."

**A14. Wanderland scene in S6** (l. 444). [R: the opened scene is not among the 169 listed] Old: "one Wanderland scene, because we had opened it; one capture group shot 12.6 minutes after it". New: "one Wanderland scene shot 12.6 minutes after a scene that we had opened (the opened one was never on the list)". Now the count gives the "five places and groups" of l. 294.

**A15. Figure S1 does not exist, and its two source tables do not fit together** (l. 403). [S, `LINES_RESULT.md`: table 3 has four lines and mean error, table 5 three lines and root mean square] Draw it from one counting, or delete the caption.

**A16. Small ones.** [S]
- l. 150 "The test runs once" -> "The test is scored once" (plan l. 141: after a wrong depth map a photo may be taken out and the models run again, unopened). Change section 10 of the endings too.
- l. 294 "The conditions of both tests" -> "The conditions of all our tests" (the four models and the 8% bar were also fixed after the seven benchmarks were scored).
- l. 289 "its paper millimetres" -> "the paper of the data set [15] millimetres".
- l. 62 UniMetric [7]: it finds one factor per series of photos, with sizes from a vision-language model.

**A17. Table 4, HAMMER, c_place .77 [.12, .94].** [C, but our own records already differ: -.07 in `CLAIM2_RULING.md`] With 7 places the lower end is luck of the draw. The exact one is .04. Print exact intervals for HAMMER, FIORD and ETH3D. HAMMER stays open either way.

### Known facts that are left out

| # | Where | Add | Source |
|---|---|---|---|
| A18 | 5.4, l. 251 | RELLIS-3D: +2.4% [-6.8, 11.3]. Over MoGe-2 plus the constant: ZEDD +22.1% [13.4, 30.1], RELLIS-3D -17.9% [-28.9, -7.8], FIORD -38.5% [-76.1, -1.0] | N264; [R] |
| A19 | 5.4, l. 251, after "3.4%" | "the constant alone then has 4.6%, so the network is behind it (−1.2% [−7.0, 3.8])" | Table S6; [R] |
| A20 | Table S4 | A second language model failed too: 100% answered, 3.85, .19 | N101 to N103 [S] |
| A21 | 3.2 | Settings: "UniDepthV2 and UniK3D run at their highest resolution level, the other three in full precision and without their own masks. These are not all the makers' defaults." | D97, plan l. 29 [S] |
| A22 | 6 | "The settings matter for small photos: at 380 pixels width the makers' defaults gave nearer depths, UniK3D by .086 and UniDepthV2 by .035 in ln depth. For the published errors on the seven benchmarks we do not know the settings." | `LEAD_RULING_settings.md`, D99 [S] |
| A23 | S7, l. 455 | "MoGe-2 is under CC BY-NC-SA 4.0. It is in the MoGe line, in the constant and at the start of our trained network." Longer text: `limits.md`, part E | D9, D101 [S] |
| A24 | 4.3 | MetricAnything also lists Virtual KITTI, a copy of KITTI drives. ARKitScenes and Argoverse 2 (S1, S4) are training data of all four averaged models | `code/train_overlap.md` [S] |
| A25 | 3.3 | "c is the coefficient of identity of Zegers and ten Berge; the cut is the known law for the average of two correlated errors [2]". Closing note: drop "could not be read" | two checkers read it in two papers [C]; I could not open the page |
| A26 | 4.1 | The number of places seen mostly through plants or fences: the plan promises it (l. 50), no slot exists | [S] |
| A27 | 3.2 | We repaired UniDepthV2's code, which returned a map one pixel wide for about 5% of photo sizes. The published runs behind Tables 3 to 5 were not checked for this | D79 [S] |

**A28. Abstracts of B and C, conclusions of A and B:** add the warning of ending A, "This does not say that averaging beats the better line." [S] On the four old sets where the conditions hold, the average is worse than the better line by point value on all four, clearly only on iBims-1.

**A29. 5.2, all endings:** add "The cut follows from c by the formula of section 3.3 and is not a separate finding." The first review asked for it (`PAPER_DRAFT_REVIEW.md` l. 121); it is in neither file. [S]

**A30. References, titles and authors read on arXiv's own records today.** [S]
- [12] M. Liu, X. Lyu, T. Ren, P. Dai, X. Wu, Z. Zhang, J. Zhang, J. Lin, S. Shi, X. Qi.
- [21] D. Eigen, C. Puhrsch, R. Fergus. Depth Map Prediction from a Single Image using a Multi-Scale Deep Network.
- [22] R. Geirhos, K. Meding, F. A. Wichmann. Beyond accuracy: quantifying trial-by-trial behaviour of CNNs and humans by measuring error consistency.
- [23] Y. Kubota, T. Fukiage. Accuracy Does Not Guarantee Human-Likeness: Cross-Domain Human-Centered Benchmark in Monocular Depth Estimation.
- [24] R. Bommasani, K. A. Creel, A. Kumar, D. Jurafsky, P. Liang. Picking on the Same Person: Does Algorithmic Monoculture lead to Outcome Homogenization?
- [25] E. Kim, A. Garg, K. Peng, N. Garg. Correlated Errors in Large Language Models.
- [28] M. Hu, W. Yin, C. Zhang, Z. Cai, X. Long, K. Wang, H. Chen, G. Yu, C. Shen, S. Shen. Metric3Dv2: A Versatile Monocular Geometric Foundation Model for Zero-shot Metric Depth and Surface Normal Estimation. arXiv 2404.15506.
- [29] H. Lin, S. Chen, J. H. Liew, D. Y. Chen, Z. Li, G. Shi, J. Feng, B. Kang. Depth Anything 3: Recovering the Visual Space from Any Views. arXiv 2511.10647.
- [30] H. Yu, X. Qu, Y. Wang, J. Zhu, L. Ke. DepthVLM: Unlocking Dense Metric Depth Estimation in VLMs. arXiv 2605.15876.
- New: Z. Zeng et al., RSA, arXiv 2410.02924. J. Geyer et al., A2D2, arXiv 2004.06320. L. Kong et al., MoGe-3, arXiv 2607.17967. A. Bochkovskii et al., Depth Pro, arXiv 2410.02073. T. Koch et al., Evaluation of CNN-based Single-Image Depth Estimation Methods, arXiv 1805.01328 (iBims-1).
- Venues: `related.md`, part E [C]. Still open: NYUv2, KITTI, ETH3D.

---

## B. Sentences that say too much, with a careful wording

**B1. What the ruler check cannot see** (l. 121, 289). [S, plan l. 208]
- Old: "Our bounds miss an error that is common to all filters, fits and lasers."
- New: "On foot, a wrong scale of the scanner would show in nothing we measured. On trucks, an error that all lasers share is mostly not seen: with made-up lasers 2% too long our bound was .012, the true error .020. For 31 of the 75 truck places no ruler scene lies within 5 km. In made-up worlds with a few bad places the bounds held in only about 8 of 10 cases."
- Lead decides: an unfinished audit (`audit_silent/tau.md`) finds that a cloud 25 cm out of place on foot passes the check and the run is allowed. Wait for its end. If it holds, the paper must also say that only the nine trial drawings guard against such a fault.

**B2. The question is "from place to place", the answer is c** (abstracts A, B, C). [S] c also holds the common offset; on KITTI c is -.32 and c_place .69. Print "(c = {{C X}}, place part {{CP X}})".

**B3. "About 0 for unrelated errors"** (abstract). [R] Two unrelated lines with a common offset of half their scatter give c = .20, with an offset equal to it .50. The sentence before says "unrelated errors with zero mean", so "about 0 for such unrelated errors" is enough. Ending E has no such sentence before it; there write "about 0 for unrelated ones with zero mean".

**B4. The constant, abstract.** [S, Table 5] Two runs are mixed and the harm has no number. New: "it cuts MoGe-2's size error on seven benchmarks by 7.9% [5.4, 10.7] with the camera unknown and raises it by 15.3% with the true one". In 5.4 add: "Fitted on the other six benchmarks instead, a constant brings 4.2% [.8, 8.7]", and that .0407 comes from the 165 places used to stop the network's training.

**B5. "Two still did against MoGe-2 plus the constant"** (l. 275, 309). [S, K42] Only MoGe-2 gets a constant. Add: "If every model gets its own constant from the other six sets, three do; UniK3D-L then leads by 10.2% [.4, 19.3]."

**B6. "Averaging protects a user who does not know which line is better"** (l. 241, bold; contribution 2). New, not bold: "Over the ten sets, camera unknown, the average had a lower root mean square error (.131) than either line (.145 and .163). On six of the ten sets the MoGe line alone was better." [S, part 1 of `paper_numbers.out.txt`] A checker finds a lead of 9.8% [2.1, 19.2] over the MoGe line that includes 0 without KITTI, ZEDD or iBims-1 [C].

**B7. Table 1 and l. 182.** [S, N315] Add: "With the true camera the average is 26.7% [16.7, 39.4] worse than UniDepthV2-L alone." And: "On RELLIS-3D it has 23.5% [6.9, 43.9] more error than its member UniK3D-L and 27.9% [8.2, 50.2] more than its member FoundationGeo-1.1." [R] RELLIS-3D is 20 blocks of time from 5 drives. [R]

**B8. Table 4 and "What we knew before" show the unknown camera only.** [S, part 1] Add: "With the true camera the conditions hold on three sets (iBims-1, ZEDD, RELLIS-3D), and four would refute the claim (NYUv2, KITTI, DDAD, DIODE)."

**B9. RELLIS-3D "would refute" hangs on single models.** [R] c is -.24 with both members, .90 [.75, .98] without MoGe-2 and -.78 [-.89, -.65] without MetricAnything. Add one sentence under Table 4. c_place hardly moves (.35, .35, .34), which is worth saying too.

**B10. Encoders** (l. 97). [S, part 3] Old: "did not err more alike than others (.44 ... against .47 ...)". Add: "With the true camera it is .47 against .43. We give no interval, so this settles nothing."

**B11. "Four of the five leads turn into losses"** (l. 276). [S, `CLAIM2_RULING.md`, per set] KITTI carries the leads of UniK3D, FoundationGeo and Depth Pro 2 L already without the camera. Beside "16.4% without KITTI" also print the cut that hurts: without HAMMER -5.9% [-15.3, 2.8] [C].

**B12. Table 3** (l. 215). [S, part 4] MetricAnything alone (.112) is named, the largest Depth Pro 2 alone (.108) is not. It equals three averaged lines (.107). Add it.

**B13. "And found none"** (l. 53) -> "and none led to a method" (26 rejected, 5 unclear, 1 not valid, 1 passed and was dropped). [S, N115]

**B14. 79.3%** (l. 35). [S] Add: "pooled over 20 runs, 12 with and 8 without the true camera; of this kind means at least 90% of the pixels right after one factor per photo".

**B15. "All of them may misread it alike"** (l. 37) -> add "or the measured depth may be wrong (section 3.4)". The next sentence rests on runs with the true camera: say so.

**B16. S3, small network, .63 [.25, .97].** [S, K50] Add: "It is one of four such networks. Both training sources had passed a filter made with MoGe-2, and the interval held the truth in only 78 to 90% of made-up worlds."

**B17. "Checked by a separate agent"** (l. 296). Add the names of the language models and: "Checkers of one model family can miss the same fault."

**B18. "None of the model papers names either set"** (l. 140). [S] For Wanderland one agent searched, and it wrote "I did not re-read those papers" (`DATASET_CANDIDATES.md` l. 118). Repeat the search.

**B19. MAGE [6], "follows most of its design"** (l. 61). [C] It follows network, loss and schedule, not the data (measured depth instead of objects of known size) nor the starting model. Say so, or our failure reads as MAGE's.

**B20. S1 and S4, ARKitScenes and Argoverse 2.** Add "training data of all four averaged models". [S]

---

## C. The reviewer's strongest objections, with the honest answer

1. **"The answer was known before the test."** On ten old sets c runs from -.32 to .69; four hold, two refute. *Answer:* yes, it depends on the set. The new sets are rows 11 and 12 with a rule fixed first. Print both camera settings (B8). Say why the refutation bar is .25: at .15, unrelated lines would be refuted in only 26 to 46% of runs, at .25 in 63 to 82% (`OPEN_POINTS.md` l. 27).
2. **"One model turns your verdict."** *Answer:* true for c on RELLIS-3D (B9), not for c_place there. The rows without MoGe-2 are in the plan; point to them under Table 2.
3. **"A wrong ruler looks exactly like your finding, and your first look showed a wrong ruler."** *Answer:* tell the dry run (A2) and the blind spots (B1). A scale error that is the same everywhere cannot change c_place or the rank correlation; it changes c and the cut. Condition 3 moves all depths by the ruler bound, which helps only as far as that bound is right.
4. **"Nobody averages against a pooled error, and your average loses to the better line."** *Answer:* say both plainly (A28, A29, B6).
5. **"Without the main test little is left, and the controls are shown from their good side."** *Answer:* print A18, A19, B4, B5, B7. Consider telling one story, the two lines, and moving 5.4 and most of 5.5 to the supplement.
6. **"Your truck places are 28 drives."** *Answer:* A3.
7. **"Who can check that the rule came first?"** The public branch holds no file of the plan. [S] A hash of plan, endings and code in a dated public place would settle it. That needs the owner's yes.

---

## D. Wrong or overstated alarms: do not act on these

- **"No record that A2D2 comes from the same region of Germany"** (methods). Rejected. Its arXiv abstract says "three cities in the south of Germany" (2004.06320). The sentence stays; only the reference is missing. [S]
- **"28 recordings is below the plan's own minimum of 30 units"** (methods, hostile). Rejected as put. That minimum counts map cells, and there are 55. The 28 recordings must be told (A3), but no rule of the plan is broken. [S]
- **"With the cloud 25 cm ahead the true error is .037, the edge fit reports .012"** (limits). Do not quote. These numbers are not in `audit_silent/tau.md` now; it gives .067 and .028 for that case, .101 and .018 for 25 cm too low. The audit is unfinished. The direction of the point holds (B1). [S]
- **"Moving the truth by 2% moves c by .12 to .19, so the bar of .15 means nothing"** (hostile). Overstated. Condition 3 already tests c with all depths moved by the ruler bound. The objection stands only for errors that the bound misses. [S; the .12 to .19 not recomputed]
- **"The odds in 4.2 come from an older rule"** (methods). True, but no text changes: its rerun with the present code gives the same rounded words. Only note the new source. [C]
- **Title B, "Shown on {{NAME X}}", contradicts the text** (front). Not a fault. The text also says that the lines share error on X; "not shown" is about the claim for both sets. The missing "one passing set is weak evidence" in the abstract is a fair wish.
- **"Laboratory" is not the word of [1]** (related). It is our description. No change.
- **"70 other places" is wrong** (front, results, hostile). Not wrong, 4.3 explains it. "338 other photos" is safer in the abstract.
- **NUMBERS.md N305 says "known camera"** (results). A label fault in our own list, not in the paper. Correct it there.

---

## E. Limits of this merge

- Not checked by me: everything marked [C], the odds, papers [2] to [30] except where named, Tables S1 to S3 (empty).
- **The folder with the published per-photo errors of [1] is gone** from the default path of `code/paper_numbers.py`; three other copies hold four models only, without MoGe-2. So Tables 3 to 5 cannot be computed again on this Mac today, and I could not repeat the checkers' recounts on the seven benchmarks. The source is public and its revision is in `experiments/X4/K42/RESULT.md`. Fetch it again into a lasting place before submission.
- Numbers marked [R] and new here (A3, A8, A18, A19, B7, B9) need a committed script before they are printed.
- Forbidden words (D56, head of the draft): the checkers searched the draft and all endings and found none. None of my wordings uses one.
