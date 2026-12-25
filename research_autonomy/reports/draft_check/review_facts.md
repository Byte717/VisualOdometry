# Review of the changes: are they true?

2026-12-23, one reviewer who made none of the changes. Read: `git diff` on `PAPER_DRAFT.md`, `PAPER_ENDINGS.md`, `NUMBERS.md`, `endings_test.py`, and the records behind the changed sentences. Only this file was written in the repository. l. = line of the draft today.

**Result: not ready. Every recounted number is right. Three changed statements are untrue or break a rule and need a few words each.** Eleven smaller points follow.

## A. Must be changed

**1. Abstract, "by a rule fixed before any depth model ran on them" (l. 19; endings l. 91): untrue.**
The data-set paper that we cite as [15] (arXiv 2511.20620, Table 2 and appendix E.1) reports results of DUSt3R, MUSt3R, VGGT, π3, MapAnything and Depth Anything 3 on Wanderland scenes. Our own S3 counts Depth Anything 3 as a depth line. The accepted short wording of A4 has the same fault.
- Write: "by a rule fixed before **we ran any depth model on them**", as 4.2 does. It costs 3 characters: longest abstract 1,910 of 1,920.
- I read [15] through a reading tool, twice. The model names stand in the rows of Table 2.

**2. "before we ran any depth model on them" (l. 311 and heading l. 494): sounds as if the test had run.**
- "Them" are the places that LEFT the list. We never run a model on those, in any ending.
- Ending E keeps both sentences, because section 10 of the endings does not exchange them. They would stand beside "We have shown these photos to no depth model". The old words ("before any model saw them") did not say that we ran one.
- Write, true in every ending: l. 311 "Five places and groups left the lists of new places; we ran no depth model on any of them." Heading l. 494 "**Scenes that we took off the list.** We ran no depth model on any of them."

**3. "Two sets used only in the supplement (S1, S4): ARKitScenes video and Argoverse 2" (l. 168): untrue.**
- Both are among the seven families on which our own network was trained and checked (5.4, S5), and their stopping places (27 and 24 of the 165) helped to fit the constant .0407 (`reports/c1_training_data.csv`).
- The new settings limit in section 6 rests on 32 photos, 16 of them from Argoverse 2 (`REVIEW_code.md`, l. 10).
- Write: "**Two more sets,** ARKitScenes video and Argoverse 2: scored in the supplement (S1, S4), used to train and check our own size network (5.4, S5), and, for Argoverse 2, behind the note on settings in section 6. All four averaged models list both as training data."

## B. Should be changed

4. **Settings, l. 306: the size of the effect is hidden.** The record has it: UniK3D .086 and UniDepthV2 .035 nearer on average at 380 pixels (`REVIEW_code.md` l. 11 and 12, `LEAD_RULING_settings.md`, plan section 11). A stored record is enough by our rule. The whole Uni line moves by about .06 there, more than twice the ruler limit of .025, and 29 of 104 capture groups have only such photos. The reader needs this. Print A22 as accepted, with "averages, no interval". At least add "on average".
5. **Table S7, NYUv2, "no change": on the edge.** Without MetricAnything the lower end of c is .154, and .15 is needed. With other random numbers it fell below .15 in 1 of 12 repeats of 10,000 draws. The endings (rules on digits) ask for three digits so close to a limit. Write: "no change; without MetricAnything at the edge (lower end of c .154)".
6. **A7 and B14: the exact numbers can come back.** I read [1] again, separately: 394 of the 408 photos (221 HAMMER, 173 DIODE); 7.8% becomes 6.4% with six families (a family fails if more than half of its members fail, and at least four must fail); three of four MoGe-type models; 20 runs, 12 with and 8 without the camera; at least 90% of the pixels. All agree with `SUMMARY.md`. "Most" is weak for 394 of 408, and "the large majority" is vague for a definition.
7. **"All but one of its tests had their rules fixed first" (l. 53).** True today (22 of 23 rows), but it hides which one: X7.CAMERA, the recount behind the true-camera column of Table 5 and the 15.3% in the abstract. Four of the 23 rows are descriptions, not tests. The count is fixed text beside two open slots, so it can become untrue when rows are added. Write: "all but one, the comparison with the true camera in section 5.5, had their rules fixed first", and list the sentence in Appendix A.
8. **MAGE (l. 63 and 264): two differences are missing.** We also trained with half its batch (96, not 192) and about a third of its image tokens (1,200, not 3,150 to 3,600), see `R4_final/PROTOCOL.md` l. 51. And MAGE has a control close to our training: the same network trained on existing metric data went from 14.70 to 12.64 relative error (its Table S5, read today; `LITERATURE_REVIEW.md` l. 5). "No test of MAGE" is right, but it reads better for us than it is without this control. "Measured or rendered" is also not exact: part of the depth (MetricScenes) was computed from photos or video.
9. **S6, l. 494, "a capture group of its own, shot 12.6 minutes after a scene that we had opened".** By our definition (no gap of more than 60 minutes) both scenes belong to one group. Write: "the only listed scene of its capture group, shot 12.6 minutes after ...".
10. **Ending C, abstract (endings l. 163): "the lines' average lies only {{CUT X}} below the pooled error".** The words "root mean square error of" were lost. An average is not below an error. Write "the error of the lines' average lies only ...": 13 characters more, at most 1,909.
11. **Ruler, l. 305: only the better of two numbers is given.** The plan (section 11) says about .8 with a few bad places and about .63 if residential scenes are much worse than the rest. Add the second.
12. **The network on FIORD, l. 266.** The old text said that it was clearly worse than plain MoGe-2 there (−18.6% [−30.2, −.7]). Now this stands only in Table S8. Add "and clearly worse on FIORD" after "only on ZEDD".
13. **3.2, l. 101.** "UniDepthV2 and UniK3D run at ..." holds for our own runs only (correction in `LEAD_RULING_settings.md`). Begin with "In our own runs". The unchecked published runs are not only behind Tables 3 to 5, but also behind the first paragraph of 5.1, S3, S4 and Table S7. Write "The published runs of [1] were not checked for it."
14. **Small.** 3.3: the same old paper also names our c_place ("coefficient of additivity", `related.md` point 4); say so after "Neither formula is new". Reference [29]: arXiv prints "Junhao Liew", so "J. Liew".

## C. Checked and right

- **Counted again with my own program** from `errors_44runs.npz` and `gate1_records`; interval ends agree within draw noise:
  - all ten sets in Table S7, both cameras, and each model left out (only point 5 is near a limit);
  - exact intervals of c and c_place for HAMMER and FIORD;
  - RELLIS-3D .90 and −.78, c_place .35, .35, .34;
  - .131, .145, .163, the lead of 9.8%, and every set left out; six of ten; only DIODE;
  - Table 5: point values of the new column, the leads without KITTI, 16.4 and −5.9, 7.9 and −15.3;
  - 4.2; .108 and .112; 26.7, 23.5, 27.9; the three encoder pairs (.44/.47, .47/.43, .46/.51);
  - all point values of Table S8.
- **Compared with the record:** 3.1 (grid, 10% rule, places), 3.4 (parts a to c, what is subtracted), the see-through rule in 4.1, Virtual KITTI, .012 against .020, 31 of 75, 78 to 90%, Table S4, the repair of UniDepthV2, the licences, N305 and N023.
- **Read on public pages:** [31] fits one scale and shift on NYUv2 or KITTI and tests on another set; titles and authors of [12], [23], [28], [30], [31], [33], [34], [36]; "south of Germany" for A2D2.
- **Nothing else right was lost.** Every number that left the text was either replaced by a recount or moved to Table S8; the 9.5% was meant to go. `check_numbers.py`: 372 rows, 0 wrong.
- **Rules of the test:** no mark, bar or condition moved. No slot was filled.

## D. Open

- A1, A2, A3 and the second part of B1, as ordered. The draft lists them.
- `code/paper_numbers_2.py` and its output are still not in git; they must be committed with the draft.
- Not checked by me: papers [2], [26], [32], the venues, the repeated text search of B18, the exact intervals of ETH3D (my random draws agree), the odds in 4.2.
- My scripts: `/private/tmp/claude-501/s/926784174036/scratchpad/review_facts_rv/`.
