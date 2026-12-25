# Check of the draft: limits, ethics, licences, data statement, supplement

2026-12-23, one checker agent, read only. "Draft" = `reports/PAPER_DRAFT.md` (l. = its line), "endings" = `reports/PAPER_ENDINGS.md`, "plan" = `experiments/X6_claim1/PROTOCOL.md`. My part: l. 156 to 157, 285 to 296, 355 to 473, the end of the conclusion, and ending E.
**Result: 90 statements checked. 3 are wrong (2 of them small), 8 say more than the record shows, 3 are right but incomplete, 76 are right. No printed number of my part is wrong.** The main fault is what is missing: 17 facts that we know and the paper does not say. Points 1 to 5 must be settled before registration, because the texts are frozen then.

## A. Missing, although known to us (most serious first)
1. **The case we are in has no text (D102).** Laser in the wrong place on 7 of 9 trial photos, cause not found yet. If none is found, "nothing is measured and the owner is asked" (plan, section 5). The nine causes of slot WHY (endings, l. 58) and the row "No run" (plan, section 8) do not hold this case. In ending E three sentences would then be untrue: "We therefore measured it first" and "Its see-through part was also read ..." (l. 229), and "a check of the depth ruler" (l. 225). Text for 5.2: "We planned to measure it first, on scenes that would never be scored. We did not get that far."
2. **If the fault is repaired,** S6 must say: what was wrong, what was changed, that values of the four trial scenes were opened, that two new readers looked. It must also explain why our earlier format check had passed the same four scenes: "laser edges line up ... in 10 of 12 views", "overlay lines up" (`DATASET_CANDIDATES.md`, l. 110 and 121).
3. **The ruler bounds would probably not have caught this fault.** `audit_silent/tau.md` (another team, still running, 10 made-up scenes on foot): with the cloud 25 cm ahead the true error is .037, the edge fit reports .012. So only the drawings of nine photos guard against a misplaced laser. Wait for the end of that audit, then say it in 3.4 and in the limits.
4. **A wrong scale is seen by nothing** (plan, section 11). On foot there is no second laser. On trucks, all lasers 2% too long gave a bound of .012 against a true .020, and the run was allowed. The bounds cover the true error in only about .8 of made-up worlds if a few places are bad, .63 if residential scenes are much worse. 31 of the 75 truck places have no ruler scene within 5 km. My count: 71 of the 125 truck ruler scenes lie at one place.
5. **Places are less separate than they look.** The 75 truck places come from 28 recordings, up to 8 from one; 51 have a neighbour under 5 km away in another map cell (my count; `audit_silent/score.md` has the same 51 and shows intervals that are too narrow if errors are alike over 10 km: .84 instead of .95). On foot no location is published, and 20 of 104 groups seem to have clocks 12 to 13 hours slow; if so, four pairs are one group each (plan, section 11).
6. **One member can turn a result.** My count on the exposed sets, no camera, done twice with separate code; `hostile.md` has the same for RELLIS-3D:

   | c | both members | without MoGe-2 | without MetricAnything |
   |---|---:|---:|---:|
   | RELLIS-3D | -.24 [-.48, -.04] | .90 [.76, .98] | -.78 [-.89, -.64] |
   | DDAD | .61 [.47, .71] | .22 [.03, .39] | .70 [.56, .80] |
   | KITTI | -.32 [-.71, -.04] | -.14 [-.61, .17] | -.28 [-.54, -.08] |

   So "RELLIS-3D would refute" (l. 152) hangs on two members that err in opposite directions (set means -.23 and +.16). `OPEN_POINTS.md` says "Accept in advance that MoGe-2 matters a lot", and the plan reports the lines without MoGe-2 apart. The limits do not warn the reader.
7. **Model settings (D97)** are nowhere in the draft. At 380 pixels width the makers' defaults move UniK3D by .086 and UniDepthV2 by .035. The text is ready in `LEAD_RULING_settings.md`. Add: the errors on the seven benchmarks are published ones with unknown settings (D99, point 5).
8. **Licences:** one sentence (l. 455). MoGe-2 is missing: CC BY-NC-SA 4.0 (D9). It is in the main test, in the constant and at the start of the trained network. Full text in part E.
9. **Shared training data, section 4.3.**
   - MetricAnything lists not only DDAD but also Virtual KITTI, a synthetic copy of KITTI drives (`code/train_overlap.md`, point 3). KITTI carries much of Tables 4 and S6.
   - ARKitScenes video (20 scenes, 800 photos) and Argoverse 2 (20 drives, 799 photos) are used in S1 and S4 but not listed as used before. All four averaged models list both as training data (same file).
   - ZEDD, RELLIS-3D and FIORD: "new to us" is not "unseen by the models". No list that we read names them; that is no proof. FoundationGeo lists a set "Voyager" that its paper does not describe.
10. **Places seen mostly through plants or fences.** The plan (section 4) says the claim does not cover them "and the paper gives their number". There is no sentence and no slot.
11. **We repaired the public code of UniDepthV2 (D79, D93).** For about 5% of photo sizes it returned a map one pixel wide. The sizes in our own benchmark runs and in the main test are not hit (D79, points 1 and 5); the published runs behind Tables 3 to 5 were not checked. One sentence in 3.2 is enough.
12. **Two limits that our own rule wants beside the network's result** (`R4_final/PROTOCOL.md`, Amendment 5, point 5): KITTI, DDAD and HAMMER use an input shape that is only 1.4% of the training samples; the held-out places leave out the views where MoGe-2 is worst (7 to 11% in three families).
13. **A known fault in the screening code.** One map reader is half a cell off: every model looks .014 to .016 too far on Argoverse 2 and about .005 on ETH3D. It touches those of the 33 tests in S1 that use our own depth maps; they were not scored again (`FINAL_REPORT.md`, section 10, fault 1). S1 does not say so.
14. **No statement on privacy, on data and code, or on computing.** Our own entries for both new sets say "Privacy: unknown". Text in part E.
15. **Names.** S2 names none of its models. The five training sets Hypersim, TartanAir V2, MetricScenes, PanoInfinigen and CARLA are not in the list "still to be cited" (l. 351), and all but Hypersim are never named. SigLIP 2 has no reference. The detector for people (Grounding DINO, SAM 2.1) is not named.
16. **S2 leaves out two facts.** Molmo3 trained on metric depth that includes NYUv2, DIODE and DDAD, three of the ten sets. A second language model, Qwen3.5-9B, failed too (3.85 / .19).
17. **Small departures not in S6.** The decision rule of the Table 1 test was changed for 13 seconds (commits 1955010, ee973a9) before any scoring; the ARKitScenes frames were swapped before any scoring; nobody outside can check the date of our rules, because the branch is on no server.

## B. Wrong
1. **l. 444:** "Scenes that left the list ... one Wanderland scene, because we had opened it". It was never on the list (`groups/wanderland_groups60.json`, 169 scenes). Write: "three truck places ...; the one listed scene of a group shot 12.6 minutes after a Wanderland scene that we had opened (that scene was never on the list); and two scenes tagged `pose_scale`, one of them alone in its group". This also gives the "five places and groups" of l. 294.
2. **l. 294, small:** "The conditions of both tests were chosen after we had seen exposed photos". True of all three: the 8% bar of Table 1 was also fixed after the seven benchmarks were scored (`experiments/R2/PROTOCOL.md`). Write "of all our tests".
3. **l. 289, small:** "its paper millimetres" reads as the scanner maker's paper. It is the paper of the data set [15].

## C. Says more than the record shows
1. **l. 289:** "Our bounds miss an error that is common to all filters, fits and lasers". Too mild, see A3 and A4. Text in part E.
2. **l. 121 and 453, "upper 95% bounds":** add in S7 how often they held in made-up worlds (.8 and .63, A4).
3. **l. 365 and 409, Argoverse 2 and ARKitScenes:** training data of all four averaged models. On Argoverse 2 the average starts at .026, so "about five times as large" compares with a very small error; about half of the drives also got a wrong lens estimate (`experiments/R2/G2_RESULT.md`). Say both.
4. **l. 401:** "trained only on sources that none of the four averaged models lists". Both sources were filtered with MoGe-2, from whose weights MetricAnything starts, and the interval held the truth in only 78 to 90% of made-up worlds (`experiments/X8/K50/RESULT.md`). Add both.
5. **l. 418, first row of Table S5:** "better at held-out places" needs A12.
6. **l. 393, "a likely reason":** the drawn objects are off by .24 even with true depth and lens, and real objects also fail with the true lens (1.31 / .57). Geometry of the depth model is one reason, not the reason.
7. **l. 296, "checked by a separate agent":** the paper itself argues that related models share errors. Name the language models and say that checkers of one family can miss the same fault.
8. **l. 411, the bound of 7% and 6%:** right as counted, per photo. Per place, the unit used elsewhere, it is .053 and .044 (`K46/RULING.md`). Print both.

## D. Needed, but no record found
- How many people and vehicles the detector finds. D84 orders one measurement on Argoverse 2; I found no result.
- Whether faces and number plates are hidden in the two new sets. The Wanderland card and the TruckScenes page say nothing (description pages only; I opened no file of either set). Search papers [15] and [16] for it.
- The terms of the seven benchmarks (`FINAL_REPORT.md`, section 11: "We did not collect them").

## E. Text to paste (facts from the records above; {{ }} is open)
- **Limit, for l. 289:** "The rulers are not checked by others, and our own check has blind spots. The scanner's maker states an accuracy of centimetres, the paper of the data set millimetres; for the truck lasers no range error is stated. On foot, a wrong scale of the scanner would show in nothing we measured. On trucks, an error that all lasers share is mostly not seen: with made-up lasers 2% too long our bound was .012, the true error .020. For 31 of the 75 truck places the nearest ruler scene is over 5 km away. {{Trial drawings: laser wrong on 7 of 9 photos; cause and repair.}}"
- **Licences, for l. 455:** "MoGe-2 and UniK3D are under CC BY-NC-SA 4.0 and UniDepthV2 under CC BY-NC 4.0. So both lines, the average of four and our trained network, which starts from MoGe-2, are for non-commercial use only. MetricAnything's point-map model is tagged Apache 2.0 but starts from MoGe-2; we treat it as non-commercial. FoundationGeo-1.1 is under MIT. We did not accept the licence of Depth Pro 2 and use its published results. TruckScenes and Argoverse 2 (CC BY-NC-SA 4.0) and RELLIS-3D (CC BY-NC-SA 3.0) are non-commercial too; Wanderland is tagged Apache 2.0; ZEDD, FIORD, MetricScenes, the CARLA set and the published results of [1] are under CC BY 4.0. {{Terms of the seven benchmarks, ARKitScenes, Hypersim (CC BY-SA 3.0), TartanAir V2, PanoInfinigen.}}"
- **Privacy, data, code, computing (new):** "We recorded no photos. The two new sets show homes, businesses and streets, and can show people and vehicles. {{Are faces and plates hidden? Papers [15], [16].}} {{We print no photo in which a person or a number plate can be recognised: check every figure.}} {{Where code, plan and errors per photo can be had: owner.}} All work up to the trained network took 42.6 GPU hours on a shared university cluster. Later tests and the computing of the language-model agents are not counted."

## F. Checked and right
- **Recounted from lists and stored errors:** 166 scenes in 104 groups; 75 truck places in 55 cells; 50 ruler scenes in 31 groups, 30 of which hold scored scenes; 125 in 26 places; "five places and groups"; every c and c_place of Table 4.
- **Compared with `NUMBERS.md` or the source file:** S1 (all rows), Table S4, S3, S4, Tables S5 and S6, S6 (81 of 454 photos, 12.6 minutes, 36 of 60 at one spot), S7 (formulas, 71 to 502, 300 to 2,983), the numbers of the conclusion (8.8% [-6.0, 21.0] is right, `CLAIM2_RULING.md` l. 135, but has no row in `NUMBERS.md`).
- **Programs:** `reports/check_numbers.py` 332 rows, 0 wrong; `code/endings_test.py` passes. **Forbidden words** (D56, header of the draft): none in my part.
- **Read again on public pages:** licences of the five models; the eight real training sets of MoGe-2 are in the lists of both Uni models (l. 99 is right).
- **Not checked:** papers [15] and [16]; the intervals of common origin in S3 (the draft says so itself); any fresh photo or laser file. My scripts lie in a scratch folder: commit one before the table in A6 is printed.
