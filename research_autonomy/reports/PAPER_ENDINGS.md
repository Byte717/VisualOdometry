# The endings of the paper, written before the run

Research driver, 2026-12-23, third version (D61, D62, D84, D85), corrected after the check of the draft (D107), once more after two reviews of the corrections, and in "Conclusion, end" and one number of "Abstract, end" because the camera of DIODE was disputed then (D113; settled but for about 1% in width, D139) (`draft_check/EDITS.md`). Rules: `experiments/X6_claim1/PROTOCOL.md`, sections 5 and 7 to 9. If the two disagree, the plan counts. `code/endings_test.py` builds every text from this file and checks it.

**The outcome, 2026-12-24 (D131): ending E, for a tenth cause that this file did not have.** The test was stopped before the plan was registered; the ruler was not measured and no depth model was run. The text that the paper carries was written after the halt and stands in section 11. It takes the place of ending E, and the paper says so (its part S4). Endings A to D2, E for the nine older causes and E2 stay below unchanged, as a record. The commit that would have frozen this file (next paragraph) never came.

**Frozen:** this file and `PAPER_DRAFT.md`, as they stand in the commit that registers the plan. Section 4.2 of the paper prints that commit. Any later change is listed in the paper.

**After the run nobody writes, only fills in.** The key picks the ending, and each slot has a closed list of fillings. A new sentence about the test may stand only in section 5.2 of the paper and begins in print with "Added after the result:". It never goes into title, abstract, contributions, tables or conclusion.

# 1. Key

Give each set one word, the first that fits:

| Word | When |
|---|---|
| **not judged** | over 5% of the listed places (Wanderland: capture groups) lack a prediction from one of the four models. None of the set's numbers is printed |
| **refuted** | upper bound of c_place (half 1) or of c (half 2), without ruler correction, below .25. This counts even if all marks hold |
| **holds** | M1, M2 and M3. In Wanderland a mark holds only if it holds twice, as measured and after levelling the photo sizes |
| **not shown** | everything else |

| The two sets | Ending |
|---|---|
| no run (causes: slot WHY) | **E** |
| run ended after a wrong or empty depth map | **E2**, at the end of section 9 |
| holds + holds | **A** |
| holds + not shown, or holds + not judged | **B** |
| holds + refuted | **C** |
| neither holds, at least one refuted | **D1** |
| neither holds, none refuted | **D2** |

A ruler bound above .025 always leads to E, and so does a bound that cannot be read. There is no way round it. A motorway bound never does.

# 2. Slots

W = Wanderland, T = TruckScenes. **R** = the refuted set, **X** = the set that holds, **Y** = the other one. If both sets have the same word, the first letter is Wanderland and Y is TruckScenes; in D2, X and Y are always Wanderland and TruckScenes. "{{C X}}" is the value of c on set X.

| Slot | Filling |
|---|---|
| NAME | "Wanderland" / "TruckScenes" |
| PLACE | W: "indoor and outdoor places in New York City and Jersey City, centre cuts of fisheye photos from a hand-held scanner, {{RANGE W}}". T: "roads in southern Germany without motorways, mostly rural, photographed by the two front cameras of a truck, {{RANGE T}}" |
| RANGE | ".5 to 30 m" / "2 to 80 m", less the bands that were cut before the run, for example ".5 to 4 and 8 to 30 m" |
| DIST | if a band was cut before the run, in either set: ", at distances of {{RANGE W}} (Wanderland) and {{RANGE T}} (TruckScenes)" |
| N | W: "{{n}} capture groups". T: "{{n}} places in {{m}} map cells". Units used, never scenes or photos. If some were lost: "{{used}} of {{listed}}" |
| C, CP, RK, CK | c; c_place; rank correlation; c with the true camera. Always "value [lower, upper]" |
| CUT | "x to y% [lo, hi]", how far the root mean square error of the two lines' average lies below their pooled error. x: from c as measured. y: from the lowest corrected c of M3. lo: lower end of the interval of x. hi: upper end of the interval of y |
| HALF | half 1: "less than a quarter of the two lines' squared size error from place to place is shared (c_place = {{CP}})". Half 2: "less than a quarter of the two lines' squared size error is shared, so the root mean square error of their average lies more than 20.9% below their pooled error, where 29% is expected from unrelated errors with zero mean (c = {{C}})". Both: the two joined by ", and " |
| BRIEFA, HALFA | only in abstracts, where the 29% stands already: BRIEF and HALF with these words. Half 1: "under a quarter of their squared size error from place to place is shared (place part {{CP}})". Half 2: "under a quarter of their squared size error is shared (c = {{C}}), so the error of their average lies more than 20.9% below the pooled error". Both, not joined but in one sentence: "under a quarter of their squared size error is shared, both from place to place (place part {{CP}}) and in all (c = {{C}}), so the error of their average lies more than 20.9% below the pooled error" |
| P | share of places without a prediction, in % |
| OUTCOME | "was not shown" / "was not judged, because {{P}}% of its places lacked a prediction" |
| TITLEWORD | "Not Shown" / "Not Judged" |
| AGREE | if M1 and M2 hold, half 1 is not refuted, and M3 fails or half 2 is refuted: "The lines agree from place to place; their set averages are {{a}} and {{b}}; the root mean square error of their average still lies {{CUT}} below the pooled error. This is not a pass." |
| OFFSET | if only M3 holds: "This is possibly one common offset on this camera." |
| ALLHOLD | if a refuted set also meets all marks: "The three conditions hold here as well, because the whole interval of {{c_place / c / both c and c_place}} lies between .15 and .25. By our rule the refutation counts." |
| SHORT | for a set that is not shown, one sentence per mark that fell short: "The lower bound of {{M1: the place part after correction for the ruler / M2: the rank correlation / M3: the smallest corrected c}} was {{value}}{{LEVELLED}}, and .15 was needed." {{value}} is the lowest bound that this mark needs |
| LEVELLED | if that lowest bound is one after levelling (Wanderland only): " after levelling the photo sizes" |
| SIZE | Wanderland only, not in E, and only if a mark that holds on all groups fails without the scenes stored at quarter size, or a half is refuted only without them. Word for word from section 8 of the plan, as `x6_score.py` prints it: "In Wanderland, without the scenes whose photos are stored at quarter size ({{left}} of {{groups}} groups left), {{WEAKER}}. Leaving out as many random groups instead does the same in {{q}}% of 1,000 tries." |
| WEAKER | "{{M1, M2, M3}} no longer holds" / "half 1 is refuted" / "half 2 is refuted", those that apply, joined by " and " |
| TAU | τ_total of the set, as registered |
| WHY (ending E) | one part per cause and set, joined by "; and ": "the upper bound of our ruler error was {{TAU}} on {{NAME}}, and we had set .025 as the limit" / "the upper bound of our ruler error on {{NAME}} could not be read, and we had set that as a reason not to run" / "we could check the ruler at only {{n}} separate {{capture groups / places}} of {{NAME}}, and we had set 20 as the minimum" / "our ruler check on {{NAME}} was good enough at no distance" / "our ruler check on TruckScenes was good enough only beyond 40 m, where no second laser checks the truth" / "the distances at which our ruler check on {{NAME}} was good enough hold only {{s}}% of the measured depths, and we had set half as the minimum" / "too many of the scenes for the ruler check on {{NAME}} were missing ({{k}} of {{50 / 125}} scenes, and all scenes of {{j}} {{capture groups / places}}), and we had set {{2 / 6}} scenes and 1 {{capture group / place}} as the most" / "after the depth checks {{NAME}} had only {{n}} separate {{capture groups / map cells}}, and we had set {{60 / 30}} as the minimum" / "files were missing for {{m}} of the {{104 / 75}} {{capture groups / places}} of {{NAME}} that were to be scored, and we had set {{5 / 3}} as the most" |

- **"If" means always.** A sentence with a condition is printed whenever the condition is true, and never otherwise.
- **Digits.** Every bound that is compared with .15 or .25 is taken from the result file and gets three digits if it lies within .005 of the limit. The screen rounds to two digits and is never used.
- 20.9% is the cut at c = .25: 1 − √(1.25/2) = .2094, rounded down.

**Sentences per set.** They are the only text that depends on the word of a set.

| Slot | Word | Text |
|---|---|---|
| BRIEF | refuted | "On {{NAME}} ({{N}}) {{HALF}}." |
| BRIEF | not shown | "On {{NAME}} ({{N}}) it was not shown (c = {{C}})." |
| BRIEF | not judged | "On {{NAME}} it was not judged, because {{P}}% of its places lacked a prediction." |
| FULL | refuted | "On {{NAME}}, {{PLACE}}, {{HALF}}. Here c is {{C}}, c_place {{CP}} and the rank correlation {{RK}}. {{AGREE}} {{OFFSET}} {{ALLHOLD}} {{SIZE}}" |
| FULL | holds | "On {{NAME}}, {{PLACE}}, c is {{C}}, c_place {{CP}} and the rank correlation {{RK}}. All three conditions hold. The root mean square error of the average lies only {{CUT}} below the pooled error of the two lines, not the 29% expected from unrelated errors with zero mean. {{SIZE}}" |
| FULL | not shown | "On {{NAME}}, {{PLACE}}, c is {{C}}, c_place {{CP}} and the rank correlation {{RK}}. The claim was not shown there. {{SHORT}} {{AGREE}} {{OFFSET}} This neither shows nor refutes the claim. {{SIZE}}" |
| FULL | not judged | "On {{NAME}}, {{PLACE}}, the claim was not judged, because {{P}}% of its places lacked a prediction and 5% was our limit. We print no number for it." |

**Fixed for all endings**
- **Order:** a refuted set first; in B the set that holds first; otherwise Wanderland first. Table 2 always has Wanderland first.
- **No reasons.** None is given, not even a possible one. OFFSET is the only exception.
- **Section 9 of the plan:** every row goes into Table S1, for both sets, whatever it shows. No row is quoted elsewhere, except in Table 2 and its notes. The rows on the wide originals, the makers' straightened photos and whole recording days carry the marks, with the ruler bounds of the 65° cut; a changed mark is named in the notes (slot ROWNOTE). The scenes stored at quarter size alone have no marks. A mark that holds only without them stands in Table S1 and nowhere else.
- **Motorway rows** stand in Table S1 with their own ruler bounds, the measured value and the number of places. If a bound is above .025, the table says: "The upper bound of the ruler error on motorways was {{TAU}}, above our limit of .025 for the two main sets." If a bound cannot be read, the rows are left out and the table says: "Motorway places are left out, because their ruler bound could not be read."
- **The controls (section 9a):** no row is quoted in the text. {{CONTROLS_NEW}} is always "Tables S2 and S3 give every row for both sets, as measured and with the truth moved nearer and farther." For a set that was not judged, add "No table for {{NAME}}: it was not judged."
- **M1 to M3 and halves** are named in section 4.2 of the paper, beside the three conditions, because SIZE uses these names.
- **One word for one thing:** the measure is "below the pooled error" or "cut". Never "gain", "helps" or "pays" for the two lines.
- **Unused on purpose:** "nearly", "trend", "promising", "consistent with our claim", "failed only because", "open" for a set.
- **A candidate method** scored in the same run is named only in the supplement, unless its wording for pass and fail is added here before the run.

# 3. Text that is the same in all endings

**Abstract, opening.** From one photo, metric depth models mostly get a scene's shape right and its size often wrong. How much of this signed size error do two separately developed lines (MoGe: MoGe-2, MetricAnything; Uni: UniDepthV2-L, UniK3D-L) share from place to place, and what does that cost their average? They share training data and the type of encoder.

**Abstract, the test (A to D2).** We test this with the camera unknown on two laser-measured sets that no model paper we could read names{{DIST}}, by a rule fixed before we ran any depth model on them. We had claimed that on both sets the lines share part of this error, so the root mean square error of their average lies less far below their pooled error than the 29% expected from unrelated errors with zero mean. The shared part c is about 0 for such errors and 1 for equal ones.

**Abstract, end.** On 338 other photos new to us, a fixed average of four models had 16.5% [5.2, 27.6] less size error than the model named in advance [F], but is not shown to beat the best one. [P] As a control we suggest one constant fitted elsewhere: it cuts MoGe-2's size error on seven benchmarks by 7.9% [5.4, 10.7] with unknown camera and raises it by 15 to 17% with the true one. Our own size network failed its test. [E] We claim no new method.

**Contributions 2 and 3, sections 1 to 4, 5.1, 5.3 to 5.5, limits.** As in the draft, except the lines in section 10 below.

**Table 2 (A to D2).** Wanderland first. The last column has only the four words of the key, for a refuted set with "half 1", "half 2" or "both halves". A set that was not judged has "not judged" in every cell.

| Set | Units used | Set averages, MoGe line / Uni line | c | c_place | Rank correlation | Lowest bound of conditions 1 / 2 / 3 (.15 needed) | Upper bound of c / c_place (refuted below .25) | Cut below the pooled error, % | Against the MoGe line alone, % | Against the Uni line alone, % | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|

**Notes under Table 2.** The cut follows from c by the formula of section 3.3 and is not a separate finding. It is a range because a ruler error raises c: the first value comes from c as measured, the second from the smallest corrected c. It is measured against both lines taken together, not against the better line; in the two columns after it, a minus sign means that the average is worse than that line. A unit of Wanderland is a group of scenes recorded without a gap of more than 60 minutes. For Wanderland the lowest bounds include those after levelling the photo sizes (section 4.2). {{CAMNOTE}} {{FARNOTE}} {{ROWNOTE}} None of this changes the result. The other rows that we had listed beforehand are in Table S1.

| Slot | Filling |
|---|---|
| NOTES | the paragraph above. If neither set was judged, only: "Neither set was judged, so the table holds no number." |
| CAMNOTE | "With the true camera, c is {{CK}} on {{NAME}}." One part per judged set |
| FARNOTE | "Without the depths from 40 to 80 m, {{no condition changes / condition(s) {{M}} would change}} on TruckScenes. No second laser checks the truth from 40 to 80 m." / if this band was cut before the run: "Depths from 40 to 80 m were left out on TruckScenes, because our ruler check there was not good enough." Left out if TruckScenes was not judged |
| ROWNOTE | one sentence for each of these rows that changes a condition of a judged set, and none for a row that changes nothing: "With the whole published photos instead of our cut, condition(s) {{M}} would change on {{NAME}}." / "With the makers' straightened photos, condition(s) {{M}} would change on Wanderland." / "With whole recording days drawn instead of groups, condition(s) {{M}} would change on Wanderland." |

**Conclusion, end.** A fixed average of four models had 16.5% [5.2, 27.6] less size error than the model we had named in advance, on photos that were then new to us. [F] It is not shown to beat the best single model there (8.1% [−8.2, 21.1]). [P]

Two suggestions rest on photos seen before. When averaging, look for a second model of similar accuracy whose errors differ; another model of the same line added less over the pair's mean. [E] When reporting progress in size, show the baseline with one constant fitted elsewhere, and both models with the true camera. Of 18 published runs, five had less size error than MoGe-2 with an interval above 0, two still did against MoGe-2 plus the constant, and none did with the true camera. Without DIODE, a data set whose camera and kind of depth are in doubt (section 6), the five become three, with UniK3D-L right on the border; the two other counts stay. With a constant of its own for every model, the same two stayed clearly ahead and UniK3D-L was on the edge, without DIODE clearly ahead. With the true camera the largest Depth Pro 2 kept 8.8% [−6.0, 21.0], so a real lead is not ruled out. That lead hangs on HAMMER: without HAMMER and DIODE the model is clearly worse than MoGe-2 (section 5.5). [E]

We looked for a method that reads size better and did not find one. That is not evidence that none exists.

# 4. Ending A: holds on both sets

**Title.** Two Lines of Metric Depth Models Share Part of Their Size Errors from Place to Place on Wanderland and TruckScenes

**Abstract.** The lines share part of their size errors, in sign and size, on both sets: Wanderland (centre cuts of fisheye photos from a hand-held scanner, {{N X}}, c = {{C X}}, place part {{CP X}}) and TruckScenes (the two front cameras of a truck, {{N Y}}, c = {{C Y}}, place part {{CP Y}}). The root mean square error of their average lies only {{CUT X}} and {{CUT Y}} below the pooled error, not 29%. This does not say that averaging beats the better line. [F]

**Contribution 1.** A test, fixed in advance, of how much signed size error two model lines share from place to place, at new places with laser depth. The claim holds on both sets, with one kind of camera each.

**Heading.** Two lines at new places: the claim holds on both sets

**5.2.** With the camera unknown, two separately developed lines of open metric-depth models (MoGe and Uni) share part of their size errors from place to place, in sign and size, on two laser-measured sets that the model papers we could read do not name{{DIST}}. The root mean square error of their average therefore lies only {{CUT X}} (Wanderland) and {{CUT Y}} (TruckScenes) below the pooled error of the two lines, not the 29% expected from unrelated errors with zero mean. [F] (Table 2)

On Wanderland, {{PLACE X}}, c is {{C X}}, c_place {{CP X}} and the rank correlation {{RK X}}. {{SIZE X}} On TruckScenes, {{PLACE Y}}, c is {{C Y}}, c_place {{CP Y}} and the rank correlation {{RK Y}}. [F]

We say nothing about other cameras, further lines, or the cause. A shared error does not show that the photo lacks the information.

**Conclusion.** At new places of two kinds, with the camera unknown, two separately developed lines of metric depth models shared part of their size errors from place to place (Wanderland: c = {{C X}}; TruckScenes: c = {{C Y}}){{DIST}}. The root mean square error of their average lay only {{CUT X}} and {{CUT Y}} below the pooled error of the two lines, not the 29% expected from unrelated errors with zero mean. This does not say that averaging beats the better line. [F] Two sets and two lines do not make a law. The next useful test is a third line that shares neither encoder nor training photos.

**Limit.** holds on both

# 5. Ending B: holds on one set, not shown or not judged on the other

**Title.** How Much Size Error Do Two Lines of Metric Depth Models Share? Shown on {{NAME X}}, {{TITLEWORD Y}} on {{NAME Y}}

**Abstract.** On {{NAME X}} ({{N X}}) the lines share part of this error, in sign and size (c = {{C X}}, place part {{CP X}}), while on {{NAME Y}} this {{OUTCOME Y}}. On {{NAME X}} the root mean square error of the average lies only {{CUT X}} below the pooled error, not 29%. This does not say that averaging beats the better line. The claim needed both sets, so it is not shown. [F]

**Contribution 1.** A test, fixed in advance, of how much signed size error two model lines share from place to place, at new places with laser depth. The conditions hold on {{NAME X}}, while on {{NAME Y}} the claim {{OUTCOME Y}}. The claim needed both sets, so it is not shown.

**Heading.** Two lines at new places: shown on {{NAME X}}, not on {{NAME Y}}

**5.2.** With the camera unknown, the two lines share part of their size errors from place to place, in sign and size, on {{NAME X}}, while on {{NAME Y}} this {{OUTCOME Y}}. The claim needed both sets, so it is not shown. [F] (Table 2)

{{FULL X}} [F]

{{FULL Y}} [F]

One passing set is weak evidence: when we redrew exposed sets as if they were the new ones, at least one of the two passed in about 7 of 10 runs at a ruler bound of .02 and in about 6 of 10 at .025. [E, P] So the result stands for {{NAME X}} and its camera only. We do not say that the two lines share size error in general.

**Conclusion.** With the camera unknown, two separately developed lines of metric depth models shared part of their size errors from place to place on {{NAME X}} (c = {{C X}}), while on {{NAME Y}} this {{OUTCOME Y}}. On {{NAME X}} the root mean square error of their average lay only {{CUT X}} below the pooled error of the two lines, not the 29% expected from unrelated errors with zero mean. This does not say that averaging beats the better line. The claim needed both sets, so it is not shown. [F] One passing set is weak evidence.

**Limit.** {{holds on one and was not shown on the other / holds on one and was not judged on the other}}

# 6. Ending C: refuted on one set, holds on the other

**Title.** Our Claim about Size Error Shared by Two Lines of Metric Depth Models: Refuted on {{NAME R}}, Held Only on {{NAME X}}

**Abstract.** The general claim is refuted: on {{NAME R}} ({{N R}}) {{HALFA R}}. On {{NAME X}} ({{N X}}) all three conditions hold (c = {{C X}}, place part {{CP X}}), and the error of the lines' average lies only {{CUT X}} below the pooled error, not 29%. This does not say that averaging beats the better line. [F]

**Contribution 1.** A test, fixed in advance, that refutes our general claim: on {{NAME R}} {{HALF R}}. The claim holds on {{NAME X}} only, where all three conditions are met.

**Heading.** Two lines at new places: the claim is refuted on {{NAME R}} and holds only on {{NAME X}}

**5.2.** The general claim is refuted, with the camera unknown. {{FULL R}} [F] (Table 2)

The claim holds on {{NAME X}} only. {{FULL X}} [F]

One passing set is weak evidence: when we redrew exposed sets as if they were the new ones, at least one of the two passed in about 7 of 10 runs at a ruler bound of .02 and in about 6 of 10 at .025. [E, P] The two sets differ in place, camera, range and laser. The test cannot say which of these matters.

**Conclusion.** We had claimed that, with the camera unknown, two separately developed lines of metric depth models share part of their size errors from place to place on both sets{{DIST}}. The general claim is refuted: on {{NAME R}} {{HALF R}}. The claim held on {{NAME X}} only, where all three conditions were met (c = {{C X}}), and one passing set is weak evidence. [F]

**Limit.** is refuted on one and holds on the other

# 7. Ending D1: refuted, and holds nowhere

**Title.** Our Claim about Size Error Shared by Two Lines of Metric Depth Models Is Refuted at New Places

**Abstract.** The general claim is refuted: on {{NAME R}} ({{N R}}) {{HALFA R}}. {{BRIEFA Y}} [F]

**Contribution 1.** A test, fixed in advance, that refutes our own claim that two model lines share part of their size error from place to place and that averaging them therefore brings less. On {{NAME R}} {{HALF R}}. {{BRIEF Y}}

**Heading.** Two lines at new places: the claim is refuted

**5.2.** The general claim is refuted, with the camera unknown. {{FULL R}} [F] (Table 2)

{{FULL Y}} [F]

We had written the claim after seeing exposed photos, although two of those ten sets, KITTI and RELLIS-3D, would have refuted it. [E, P]

**Conclusion.** We had claimed that, with the camera unknown, two separately developed lines of metric depth models share part of their size errors from place to place on both sets{{DIST}}, and that averaging them therefore brings less. The general claim is refuted: on {{NAME R}} {{HALF R}}. {{BRIEF Y}} [F]

**Limit.** is refuted, and holds on neither

# 8. Ending D2: not shown on either set

**Title.** Do Two Lines of Metric Depth Models Share Size Error? A Test at New Places That {{Neither Showed nor Refuted It / if a set was not judged: Did Not Show It}}

**Abstract.** We could not show this claim. {{BRIEF X}} {{BRIEF Y}} {{If at least one set was judged: The numbers do not refute the claim either.}} [F]

**Contribution 1.** A test, fixed in advance, of how much signed size error two model lines share from place to place, at new places with laser depth. The claim is not shown. {{BRIEF X}} {{BRIEF Y}}

**Heading.** Two lines at new places: the claim is not shown

**5.2.** The claim is not shown, with the camera unknown. {{FULL X}} [F] (Table 2)

{{FULL Y}} [F]

The question stays open.

**Conclusion.** We asked whether two separately developed lines of metric depth models share part of their size errors at new places, with the camera unknown. We could not show it. {{BRIEF X}} {{BRIEF Y}} [F] The question stays open.

**Limit.** {{was not shown on either / was not shown on one and not judged on the other / was judged on neither}}

# 9. Ending E: no run

**Title.** Do Two Lines of Metric Depth Models Share Size Error at New Places? A Planned Test We Did Not Run, Seven Benchmarks, and Two Suggested Controls

**Abstract.** We planned a test on two new sets of places with laser depth, with the camera unknown and all rules fixed in advance. We did not run it: {{WHY}}. We have shown these photos to no depth model, and the question stays open at new places. On seven common benchmarks the shared part c (1 for equal errors, about 0 for unrelated ones with zero mean) runs from −.32 on KITTI to .69 on iBims-1, and on three of the seven its interval includes 0. [E]

**Contribution 1.** A plan, fixed in advance, for testing this at new places, and a check of the depth ruler that uses no depth model. We did not run the test: {{WHY}}.

**Heading.** The test we did not run

**5.2.** A wrong ruler moves all models together and looks like shared error. We therefore measured it first, on scenes that would never be scored (Table 2). Its see-through part was also read from the laser of the places to be scored, without any model. [F]

We did not run the test: {{WHY}}. {{If only one set has a cause: We do not run the other set alone, because the claim was about both.}} We have shown these photos to no depth model. The full plan is published with this paper.

**Conclusion.** We could not test at new places whether two lines of metric depth models share size error: {{WHY}}. On seven benchmarks seen before, the shared part c runs from −.32 on KITTI to .69 on iBims-1. [E] The question stays open at new places.

**Table 2 in E.** Per set: scenes and places used; the pull that cells changed by the stricter filter could have on a median; the change from the best fit to photo edges, and from the second laser (trucks only, up to 40 m); the root of the sum of their squares; what the scored places add to the first part; the upper 95% bound, τ_total and τ_place. "–" where nothing could be measured.

**Not allowed in E:** any sentence on what the test would have shown on these photos.

**Tenth cause, written after the halt (2026-12-24).** The nine causes above all come after the ruler was measured. Here it was not: the laser did not fit the photos in the dry run, the plan was never registered, and the test was stopped. Ending E would say untrue things about that ("fixed in advance", "We therefore measured it first"). The paper therefore carries the text of section 11.

**E2, run ended after a wrong or empty depth map.** The text of E. WHY is: "one of the models gave no usable depth map for one of the photos, and of the two ways we had set for this case we chose to end the run without a score". The sentence on one set with a cause is left out. These words are replaced wherever they stand:
- "We have shown these photos to no depth model, and the question" -> "At least one model had already seen some or all of these photos, but no error was computed, and the question"
- "We have shown these photos to no depth model." -> "At least one model had already seen some or all of these photos, but no error was computed."
- "We did not run it:" -> "We ended it before any error was computed:"
- "We did not run the test:" -> "We ended the test before any error was computed:"
- "A Planned Test We Did Not Run" -> "A Planned Test We Ended without a Result"
- "The test we did not run" -> "The test we ended without a result"
- "The test was not run." -> "The test was started and ended without a score."

# 10. The other places in the draft that depend on the ending

| Draft text | A to D2 | E |
|---|---|---|
| Limits: "Our claim {{LIMIT}}." | the line "Limit" of the ending | "Our claim was not tested." |
| 4.2: "The test is scored once." | stays | "The test was not run." |
| 4.2: ", before we ran any depth model on these photos." | stays | ". We have shown these photos to no depth model." |
| 5.5: the paragraph from "The run on the new places also gives this comparison" to {{CONTROLS_NEW}} | stays | deleted |
| Caption "Table 2. Two model lines at new places, unknown camera." | stays | "Table 2. Error of the depth ruler, measured on scenes that were never scored." |
| Supplement: "Tables S1 to S3 come from the run" and the rest of that paragraph | stays | deleted |
| Limits: "Only Table 1 and the test of section 4.2 use data that were new to us." | stays | "Only Table 1 uses data that were new to us." |

**For the tenth cause (new, after the halt)** see the end of section 11.

In A, B and C the failed ideas and sources stay in the supplement (S1, S2). In D1, D2 and E they move into the paper as section 5.6. Nothing else moves.

# 11. The text that the paper carries (tenth cause, written after the halt)

New on 2026-12-24, second version. The first version kept the title, the abstract and most sentences of ending E and changed five of them. Two reviews found that it told the reader too little: that the plan was never registered, that there is no result for or against, that stopping was our own choice, and that the cause in the makers' data is not proven. It also kept a title about a question that the paper does not answer. So these texts are new as a whole. `code/endings_test.py` compares them word for word with the draft.

**Title.** How Much of a Size Gain in Metric Depth Is One Constant? Controls on Seven Benchmarks, and a Test at New Places That We Did Not Run

**Abstract.** From one photo, metric depth models often get a scene's shape right and its size wrong. What is a claimed size gain worth, and how far do two lines of models share size error? Scaling MoGe-2's depths by one constant, fitted elsewhere, cuts its size error on seven benchmarks by 7.9%, camera unknown. Two main results hold with the seven as a sample. First, with the true camera the constant raises the error, by 17.0% [6.4, 28.6] typically, and by point value on all seven. As far as we can tell, these photos were cropped with the true camera; uncropped, only the mean of these seven shows it (6.7% [4.0, 9.7]; not without HAMMER). Second, with unknown camera the errors of the two lines (MoGe: MoGe-2, MetricAnything; Uni: UniDepthV2-L, UniK3D-L) agree from place to place: this part averages .54 [.29, .79] (1 = full agreement; uncropped .50). They share training data; a new set may show neither result. No published run's lead over MoGe-2 holds so. On these seven, leads change with constant, camera and crop; we suggest showing all three. With the true camera none of 18 runs is shown ahead cropped; of five run uncropped, the largest Depth Pro 2 is (19.5% [7.6, 29.9]; not without KITTI). [E] On 338 photos of three sets new to us, cropped alike, camera unknown, a fixed average of four models had 16.5% [5.2, 27.6] less size error than the model named in advance [F], but is not shown to beat the best of five we ran. [P] We take the measured depth as right. A wrong one can look the same. A later check against the photos could not decide on seven of ten sets and cannot see a wrong distance on any. [E, P] We planned to test the lines at new places; the plan was never registered and the test never run: no result for or against. In 3 of 4 trial scenes our AI agents saw laser points beside near things; in made-up trials even a perfect repair rarely met our error limit, so we stopped. We claim no new method.

**Contribution 4.** An observation on the published laser points of two data sets, made by our AI agents (section 6) in four scenes and, as far as our records show, checked by no person (section 5.2). Because of it we gave up a test at new places that we had planned. The plan was never registered and the test never run, so there is no result for or against.

**Heading.** The test we did not run

**5.2.** A wrong ruler moves all models together and looks like shared error. We therefore planned to measure it first, on scenes that would never be scored. We did not get that far.

We did not run the test. The plan was never registered, and there is no result for or against. In 3 of 4 scenes opened for a trial, the published laser points, drawn into the photos with the published camera places and times, lay beside near things; most far things fitted. We found no fault in our own program that explains this, and no published correction. By the conditions that we had set, the full size of a repair counts as ruler error. So in made-up trials even a perfect repair of our own would hardly ever have met our error limit, and we did not loosen that limit. The person who set our mission then stopped the test, as we had advised (S4). We have shown these photos to no depth model. The full plan can be published with this paper.

**Conclusion.** We did not test at new places whether two lines of metric depth models share size error. The plan was never registered and the test never run; it was stopped on our own advice (section 5.2), and S4 gives the odds, reckoned on old photos, that we knew by then. There is no result for or against, and the question stays open. On seven benchmarks seen before, with unknown camera, the errors of the two lines rise and fall together from place to place: this place part averages .54 [.29, .79] over the benchmarks (1 = full agreement) and is positive on all seven, with an interval above 0 on five, on HAMMER only just. A new benchmark may show none, and with the true camera the part is negative on DIODE. A wrong measured depth can look the same. We take the measured depth as right. A check made afterwards asked only whether it lies on the things in the photos. It could not decide on seven of the ten sets, and it cannot see a wrong distance on any (section 5.3). [E, P]

**Conclusion, end.** A fixed average of four models had 16.5% [5.2, 27.6] less size error than the model we had named in advance, with unknown camera, on photos that were then new to us and had been cut with the true camera. [F] It is not shown to beat the best of the five models that we ran there (8.1% [−8.2, 21.1]). [P]

Two suggestions rest on photos seen before. *When averaging,* look for a second model of similar accuracy whose errors differ; another model of the same line added less over the pair's mean, by a comparison that we made after we had seen the results. [E] With unknown camera, on none of the ten sets did the average of our two lines clearly beat the better line; with the true camera it did on two, NYUv2 (23.2% [14.3, 28.7]) and KITTI (37.9% [18.4, 50.8]), but was clearly worse on iBims-1 and RELLIS-3D (section 5.3). Which line is better is known only afterwards. [E, P]

*When reporting progress in size,* show the older model with one constant fitted elsewhere, show both models with the true camera, as [1] does, and say how the photos were cut and with how many tokens each model ran. With the benchmarks as the sample one result on these controls holds: once the true camera is given, the constant harms MoGe-2 (cut photos, all seven sets). No lead of a published run does. On the seven sets themselves, of 18 published runs [1], five had less size error than MoGe-2 with an interval above 0, two still did against MoGe-2 plus the constant (the largest Depth Pro 2 and MetricAnything, which lists DDAD and a synthetic copy of KITTI as training data), and with the true camera none was shown ahead. The same two stayed ahead with a constant of its own for every model. These counts are for cut photos and for these seven benchmarks: each changes if a certain set is left out, and with the benchmarks as the sample none of the leads holds (S9). That does not make the models equal; seven benchmarks cannot tell. On whole photos we ran four of the five again. With unknown camera MetricAnything is ahead of MoGe-2, also beside the constant (this not without DDAD), UniK3D-L is on the edge, FoundationGeo-1.1 is not shown ahead, and on the largest Depth Pro 2 we give no verdict, because a control failed. With the true camera the largest Depth Pro 2 is ahead (19.5% [7.6, 29.9]; not shown without KITTI), and none of the other three is (section 5.5). [E]

Neither control is a neutral judge. Among eight models that we tried as the older one, the constant changed comparisons almost only with MoGe-2 (in larger sizes with MoGe-3; S9), and with the true camera it raised the error of MoGe-2 on all seven benchmarks (cut photos). [E] The true camera takes away a part of the task: a lead that is lost there can still be skill at reading the lens. And on RELLIS-3D it doubled the error of MoGe-2 for a reason that we do not know. [P]

We looked for a method that reads size better and did not find one. That is not evidence that none exists.

**Limit.** The test at new places was not run

**What else depends on it**
- **The reason** stands in full only in section 5.2. Title, abstract, contributions and conclusion say what was seen and never call a cause proven.
- **Table 2:** "Table 2. What was off in the published depth of the four scenes of the trial." It is no table of ruler errors.
- **Not carried out from section 10, column E:** the plan is one paragraph in section 4.1 of the paper, and "Our claim was not tested" became the line "Limit" above. "The test was not run.", ". We have shown these photos to no depth model." and "Only Table 1 tests models on data that were new to us." stand as column E has them.
- **Finding and repair** stand in section 5.2 after this text and begin in print with "Added after the halt:".
- **Not allowed, as in E:** any sentence on what the test would have shown on these photos. The odds that were known when the test was stopped stand in S4 of the paper, as odds on old photos.
- **Numbers of sections:** this section uses the numbers of the repaired draft (section 4.1 is the plan, S4 the departures). Sections 1 to 10 of this file keep the older ones (4.2 the rule, S6 the departures).
- **Makers:** one sentence in section 5.2 says whether they were asked. It is a slot of the draft with three fixed fillings (Appendix A there), because the owner decides.
