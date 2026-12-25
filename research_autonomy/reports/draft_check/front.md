# Check of the front: title, abstract in all endings, introduction, contributions

2026-12-23, one checker agent, read only. "Draft" = `reports/PAPER_DRAFT.md`, "endings" = `reports/PAPER_ENDINGS.md`, "[1]" = arXiv 2611.20518, read again on its web page by a reading tool. The plan says "NOT REGISTERED", so the endings can still be changed.
53 statements checked: 4 wrong, 13 too strong or mixed, 2 without a record of their own, 34 right.

## A. Wrong
1. **Ending E has no text for the halt we are in** (endings l. 58, slot WHY; used in the abstract l. 223 and contribution l. 225).
   - The plan, section 5: if a reader says "wrong" and no fault is found, nothing is measured. D102: wrong on 7 of 9 trial photos. None of the nine causes says this; the row "No run" in section 8 of the plan does not either.
   - Add: "the laser did not lie in the right place on {{k}} of our 9 trial photos, and we found no fault that our rules allowed us to repair". The abstract then has 1,350 characters (limit 1,920).
   - `code/endings_test.py` l. 153 expects exactly nine causes. Section 5.2 of ending E ("We therefore measured it first") and its Table 2 would also be untrue in this case.
2. **"by a rule fixed before any model saw a photo"** (draft l. 19, endings l. 91).
   - Not true: a detector network (Grounding DINO, SAM 2.1) gets every photo before registration (plan, section 4 and section 5, step 3). Section 4.1 also says it is not proven that no model saw these places.
   - Write, as section 4.2 does: "by a rule fixed before we ran any depth model on these photos".
3. **"The shared part c is 1 for equal, about 0 for unrelated errors"** (draft l. 19, endings l. 91 and l. 223).
   - Only true if at least one line is right on average (section 3.3 says so). Made-up check, 75 places, two unrelated lines, scatter .1: common offset .05 gives c = .20, offset .1 gives c = .50.
   - Write: "about 0 for unrelated errors with zero mean".
4. **"A later, unregistered search"** (draft l. 53).
   - `EXPERIMENT_LEDGER.jsonl` marks 22 of the 23 rows whose name begins with X as registered (rules fixed first); only X7.CAMERA is not. The rules of X12 were also frozen before any result (D100).
   - Write: "A later search that was not in the first plan wrote down ... more; all but one of its tests had their rules fixed first". Today: 70 ideas (`CURRENT_STATE.md` l. 15), X12 not counted.

## B. Says more than the record, or mixes settings
5. **The abstract asks about "place to place" and answers with c** (opening; A, B, C; title A). c also holds the common offset. The place-to-place number is c_place, and the two differ in both directions (exposed: KITTI -.32 / .69, NYUv2 .40 / .77, FIORD .60 / .41). Print both: "(c = {{C X}}, from place to place {{CP X}})".
6. **The constant** (draft l. 25, endings l. 93): "cuts ... by 7.6% [5.0, 10.4] ... and raises it with the true one".
   - Two different runs of MoGe-2 in one sentence, and the size of the harm is left out. In the published run the pair is +7.9 [5.4, 10.7] and -15.3 [-19.7, -11.7] (`CLAIM2_RULING.md`, table 1): the harm is twice the help.
   - It is a mean of seven sets. On NYUv2 the constant hurts without the camera too (-8.2 [-15.4, -1.1]).
   - Write: "on average over seven benchmarks it cuts MoGe-2's size error by 7.9% [5.4, 10.7] with the camera unknown and raises it by 15.3% [11.7, 19.7] with the true one".
7. **"On 70 other places new to us"** (draft l. 25, endings l. 93). They are 46 scenes, 20 blocks of time on one campus and 4 scenes on another (section 4.3). Write "70 units (46 scenes and two campuses)". Say "with the camera unknown" for the 16.5%, here and in contribution 2.
8. **"Averaging is a protection for someone who does not know which model is the better one"** (draft l. 48). A finding without a mark. The record is about two lines on ten exposed sets (.131 against .145 and .163, N317), not about four models. With the true camera the average of four is 26.7% [16.7, 39.4] worse than UniDepthV2-L alone (N315, [P]). Add "with the camera unknown" and [E, P].
9. **79.3%** (draft l. 35). [1] pools 16,146 failures of 20 runs: 12 with the true camera, 8 without. "Of this kind" also needs its rule: at least 90% of the pixels are right after one factor per photo. Add both.
10. **"some photos defeat many models, and on two data sets most failing models err in the same direction"** (draft l. 37). In [1] both hold with the TRUE camera, the second only on photos that at least 6 of 12 models fail. This paper asks with the camera unknown. Add "with the true camera".
11. **"the information may be missing, or all of them may misread it alike"** (draft l. 37). The third reason is left out: the measured depth is wrong, which "looks exactly like shared model error" (section 3.4). After D102 a reviewer will ask this first. Add "or the measured depth is wrong (section 3.4)".
12. **"beyond the eight laboratory sequences studied in [1]"** (draft l. 39). [1], Tables H.1 to H.7, also lists the models' signed average size bias on each of the seven benchmarks, with the camera and, where a model runs without it, without. Open is the agreement from photo to photo inside a set. Write: "... agree from photo to photo within a data set; [1] gives averages per data set and eight laboratory sequences".
13. **"tested 33 of them cheaply, and found none"** (draft l. 53). 26 rejected, 5 unclear, 1 test not valid, 1 passed and was dropped later. Write "none led to a method".
14. **"MetricAnything"** in the abstract. It has two public models, and the depth-map one is not in the MoGe line (`LINES_RESULT.md` l. 40). Write "MetricAnything's point-map model".
15. **Title B, "Shown on {{NAME X}}"**, while the text says the claim "is not shown" and one passing set "is weak evidence". The abstract of B leaves that last point out. Title: "Conditions Met on {{NAME X}}, {{TITLEWORD Y}} on {{NAME Y}}"; add "One passing set is weak evidence." to the abstract.
16. **Abstracts C and D1** use words that no abstract explains: "all three conditions hold" (C) and "c_place" (C and D1, if half 1 is refuted). Write "On {{NAME X}} alone the lines share part of it" and "(place-to-place part {{CP}})".
17. **Abstract E gets too long**: up to 2,592 characters with several causes (`endings_test.out.txt`); arXiv takes 1,920. The code checks the limit only for A to D2 (l. 217). Let the abstract name the first cause and "and other reasons (section 5.2)".

## C. No record of its own
18. "The second is common practice" (true camera for both models, draft l. 49): the only source is that [1] recommends it (section 5.5). Cite [1] or two papers that do it.
19. "no model paper we could read names" the two sets: one text search in five papers by one agent; for Wanderland the checker writes "I did not re-read those papers" (`DATASET_CANDIDATES.md` l. 118). Repeat it before submission.

## D. Right (recomputed or read in the record)
- 16.5 [5.2, 27.6] and 8.1 [-8.2, 21.1]: `experiments/R2/gate1.json`, `gate1_post.json` (16.48, 5.20, 27.57; 8.11, -8.22, 21.10). UniK3D-L is the best of the five single models there (.178). MetricAnything was named first (`experiments/R2/PROTOCOL.md`).
- 7.6 [5.0, 10.4], and the trained network failed: `results/r4_C1/verdict.json` (7.62, 4.96, 10.39; third condition false).
- 29% = 1 - sqrt(1/2) = 29.3%. 20.9% = 1 - sqrt(1.25/2) = 20.94%. The 24% at c = .15 is 24.2%.
- Ending E: c from -.32 (KITTI) to .69 (iBims-1); the interval includes 0 on three of seven (HAMMER, DIODE, ETH3D): `code/paper_numbers.out.txt`, part 1.
- Ending E, "shown to no depth model": still true (D102).
- 51 ideas in one round (18 + 33), 33 tested; both lists were committed before the first test (9d1b53a, c55937d).
- "Same kind of image encoder", "share training data", "separately developed": `LINES_RESULT.md`, `code/train_overlap.md`, D56.
- "a failure is a photo with fewer than half of its pixels within a factor of 1.25": [1], Table 2.
- "One reason came back": rulers .63 and .79 (S2), views (`experiments/R2/G2_RESULT.md`), with other causes named.
- Forbidden words: all 25 phrases of `endings_test.py` searched in the front and in all endings; none found.

## E. New facts that the front does not need but the draft does
- **Settings (D97):** the draft never names them (no hit for "settings", "default", "resolution"). The plan names them in its sections 2 and 11, so sections 3.2 and 6 of the paper need them: on photos 380 pixels wide, the makers' defaults and our settings differ by .086 (UniK3D) and .035 (UniDepthV2) in ln depth.
- **Dry run (D102):** section S6 needs one sentence: laser wrong on 7 of 9 trial photos, their values opened, what was changed before registration.
- **Licence (D9):** S7 says only "non-commercial use". Name MoGe-2 as CC BY-NC-SA 4.0.
