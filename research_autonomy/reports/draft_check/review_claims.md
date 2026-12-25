# Review of the corrected draft and its endings: claims, rules, words, length

2026-12-23, one reviewer who made none of the changes. Read whole: `PAPER_DRAFT.md`, `PAPER_ENDINGS.md`, both diffs, the plan, `SUMMARY.md`, `EDITS.md`, `paper_numbers_2.out.txt`, and built texts of A (2), B (2), C (2), D1 (3), D2 (3) and E (2). Nothing was edited. "l." = line of the draft unless another file is named.

**Verdict: not ready, but close.** Seven sentences need a small repair (part A). No rule, mark or limit of the main test has changed, no slot is filled, and no sentence says that the test has run.

---

## A. Repair before the commit

**1. The note under Table S4 now points at the wrong row** (l. 417). New through A20.
- The table has four rows since the second language model came in. "The first and third source were repaired" now reads as if row 3, Qwen3.5-9B, had been repaired. Meant are the painted ruler (1.76 / .23) and the real objects (2.87 / .56), N203 and N206.
- New: "The painted ruler and the real objects were repaired after we had seen their first pictures." In l. 419 also "A likely reason for the painted ruler" instead of "for the first".

**2. "While c_place hardly moves (.35, .35, .34)"** (l. 254). New through B9, and it says more than the recount.
- `paper_numbers_2.out.txt`, part B9, has two more cases for RELLIS-3D: .42 without UniDepthV2-L and .23 without UniK3D-L. The sentence shows only the two that do not move.
- New: "c_place is .35 with all four, .35 and .34 in these two cases, .42 without UniDepthV2-L and .23 without UniK3D-L; every one of these intervals includes 0."

**3. A bad result has left the main text** (l. 266). New through A18.
- Before: the network was "18.6% [.7, 30.2] worse on FIORD" than MoGe-2. Now: "clearly better than MoGe-2 only on ZEDD". That it is clearly worse on FIORD stands only in Table S8.
- New: "On the three later sets the network was clearly better than MoGe-2 on ZEDD and clearly worse on FIORD."

**4. The limit on the settings lost its size** (l. 306). A22, "done otherwise".
- The lead's ruling (`LEAD_RULING_settings.md`, "Text for the limits") and A22 give .086 for UniK3D and .035 for UniDepthV2. The editor left them out because they have no interval. The rule asks for a script or a stored record, and the record exists.
- Without the numbers the limit reads as harmless. In fact .086 is twice the constant of section 5.4 and over three times the ruler limit of .025, and photos of this width are the only ones in 29 of the 104 Wanderland groups.
- New: "At a width of 380 pixels the makers' defaults gave nearer depths than our settings, on 32 exposed photos on average by .086 (UniK3D) and .035 (UniDepthV2) in ln depth; we have no interval for this. {{N_QUARTER_GROUPS}} capture groups have only photos of about this width."

**5. The 4.2% comes from another run than the text around it** (l. 262). New through B4.
- Table 5's note (l. 286) says that section 5.4 uses our own run of MoGe-2. The 4.2% [.6, 8.5] is from the published run (N351), where the fixed constant gives 7.9%, not 7.6%. B4 was meant to end just this mixing in the abstract; it moved to 5.4.
- New: "Fitted on the other six benchmarks instead, a constant brings 4.2% [.6, 8.5] on the published run, where .0407 brings 7.9%."

**6. The search does not support the wider wording on novelty** (l. 49, l. 67). A6.
- Before: no such control "for general depth models". Now: "for models that already predict metres". The word "general" is gone, so the claim also covers special fields. But l. 65 itself says that [18] uses one factor as a control in a medical size task, and our record says only "general depth models" (plan, section 9a, about 14 searches). Whether the models of [18] predict metres is in no record of ours.
- New, in both places: "for general models that already predict metres".

**7. The odds in 4.2 are known to be too good** (l. 162). Not caused by this edit, but it is nowhere listed as open.
- D110 (21:49, before this edit): FIORD is a campus and was counted as a truck set; "the odds are too good as printed". By `audit_silent/odds.md`, with FIORD on foot: both sets pass in .14 of runs instead of .18 at a ruler bound of .02, and in .07 instead of .10 at .025. At least one set refutes in .68 instead of .53. So "about half of the runs" should be about two thirds.
- "7 of 10" and "6 of 10" in endings B and C stay right when rounded (.67 and .55).
- This is not the alarm that part D of `SUMMARY.md` rejected. That one was about an older rule.
- Now: add it to the open list in Appendix A. Change the words when the changed `x6_odds.py` has a stored output.

---

## B. Smaller points

**Wording**
1. l. 59: "Counted by model family instead of by model, the share is a little smaller" now follows the 99.5% and 82%, so "the share" reads as the share of models that err the same way. Meant are the 7.8% of photos. Put it directly after that sentence: "Counted by model family, shared failures hold for somewhat fewer photos."
2. Abstract of ending C (endings l. 163 and slot HALFA): one abstract calls the same quantity "c_place" for one set and "place part" for the other, and explains neither. The endings file asks for one word for one thing. Write "(place part {{CP}})" in HALFA too. It adds 1 character per use.
3. l. 162 and Table S7: with the true camera nothing can "refute the claim", because the claim is about the unknown camera. Better: "by the same rule four would count as refuted".
4. Table S7 calls a set "open". Section 4.2 calls the same state "not shown", and the endings file does not want "open" for a set. Use "not shown".
5. l. 158 says that condition 3 is there because a ruler that is off everywhere "would otherwise pass unnoticed". l. 305 says that a wrong scale of the scanner shows in nothing we measure. Add in l. 158: "This helps only as far as the bound is right (section 6)."
6. l. 97: a reader knows five models, which make 10 pairs, but finds 12 and 11 pairs. Say "among eight published models".
7. l. 101 tells of the repaired fault and leaves the reader to wonder about Table 1. D79, point 1, has the answer: "The photos of Table 1 have no such size."
8. "Table S7" stands in section S3 and "section S7" is something else; Tables S7 and S5 are out of order. Number the tables again.

**Numbers fixed beside a slot**
9. l. 53, "all but one of its tests": the two counts beside it are slots that will be filled later. The "one" can become wrong then. Make it a slot or add it to that row of Appendix A.
10. l. 305, "31 of the 75 truck places": to be counted again, but only a comment says so. Put it into Appendix A.
11. Appendix A, SEE_THROUGH: "if nothing was counted, the paragraph goes". With this, a count of 0 would also delete the limit "The claim does not cover places seen mostly through plants or fences". The plan (section 4) wants the limit and the number. Write: "0 is printed; the paragraph goes only if there was no count."

**Rulings**
12. D104 asks that averages which contain the locked ETH3D scenes are marked when quoted. l. 35 (79.3%) and l. 59 (7.8%) quote [1], whose ETH3D holds all 454 photos (N288). One sentence in S6 is enough: "The shares that we quote from [1] include these photos."

**Endings, there before this edit, but frozen at registration**
13. Ending C, 6 of its 48 pairs of states: the refuted set also meets all three conditions. Then 5.2 says "The three conditions hold here as well" and right after it "The conditions hold on {{NAME X}} only"; contribution 1 and conclusion say "alone" and "only" too. Very unlikely with about 100 units, but a plain contradiction.
14. Ending E: "before we ran any depth model on them" (l. 154, 311, 494) sounds as if models ran later, while E says that no depth model has seen these photos. Add these places to section 10 of the endings, together with A1.

---

## C. Length of the abstract

Run again: `code/endings_test.py` ends with "ok" and gives the same lengths as the stored output (A 1,854, B 1,782, C 1,896, D1 1,907, D2 1,551, E 2,587).

**The 1,907 is not the true maximum.** The test's made-up values have no minus signs and no lost units. With my own fillings, distances cut in both sets each time:

| Filling | C | D1 |
|---|---:|---:|
| as in the test | 1,896 | 1,907 |
| minus signs in the refuted values, as on KITTI | 1,902 | 1,919 |
| units lost in both sets ("99 of 104 capture groups") | 1,909 | 1,920 |
| both | 1,915 | **1,932** |

- Only the rarest case goes over: both halves refuted on both sets, distances cut, units lost. Two gaps in the truck distances would add about 13 more characters. Before this edit it was worse (1,919 in the test).
- After registration nobody may shorten. So either cut about 25 characters now, or fix one sentence that goes first. Let the test use minus signs and "n of m".
- Ending E: every mix of up to five causes fits (1,916 at most). From six causes on it can be too long; 7,561 of the 14,799 mixes are. This belongs to A1.

---

## D. Checked and found right

- **Rules.** In 4.2 only "runs once" became "is scored once", as the plan has it. Bars of .15 and .25, 5% rule, minimum of 60 and 30, the .025 stop, levelling, key and order of the endings: unchanged. The new texts on the see-through rule, the 10% rule, τ_place and the three parts of the ruler check agree with sections 4 and 5 of the plan.
- **What the endings claim.** Nothing became stronger. A, B and C now warn that averaging is not shown to beat the better line; the notes say that the cut follows from c.
- **The main test.** All places that speak of its result are slots or carry the text of an ending. Ending E and its replacements are unchanged, except for "with zero mean" and the shared abstract text.
- **Left as they are, by order:** A1, A2, A3 and the second part of B1. All four are on the open list in Appendix A.
- **Rejected alarms** (part D of `SUMMARY.md`): none was acted on, except the label of N305, which that part asks for.
- **Forbidden words** (D56, head of the draft, list of the test): none in the printed text of the draft or in the built endings.
- **Marks.** The new sentences keep [E], [P] and [F] apart. Table S7 is [E, P], Table S8 is [P], both rightly.
- **Table S7** agrees cell by cell with parts B8 and B9 of `paper_numbers_2.out.txt`; Table S8, the new column of Table 5 and the exact intervals of Table 4 agree with parts A18, B5, B5b and A17.

## E. Limits of this review

- I read 14 of the 16,009 built texts; the test covers the others by its own rules.
- I did not recount data, open any paper, or check the references.
- Item A7 rests on D110 and on the audit's numbers; I did not run the odds.
- One run of `endings_test.py` with written texts took about two minutes, over the limit of one.
- `code/x6_odds.py` is also changed in the working folder (21:56). That is not part of the editor's list, and I did not review it.
