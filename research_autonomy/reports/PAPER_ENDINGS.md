# The endings of the paper, written before the run

Research driver, 2026-12-23, second version (D61, D62). Rules: `experiments/X6_claim1/PROTOCOL.md`, sections 7 to 9. If the two disagree, the plan counts. `code/endings_test.py` builds every text from this file and checks it.

**Frozen:** this file and `PAPER_DRAFT.md`, as they stand in the commit that registers the plan. Section 4.2 of the paper prints that commit. Any later change is listed in the paper.

**After the run nobody writes, only fills in.** The key picks the ending, and each slot has a closed list of fillings. A new sentence about the test may stand only in section 5.2 of the paper and begins in print with "Added after the result:". It never goes into title, abstract, contributions, tables or conclusion.

# 1. Key

Give each set one word, the first that fits:

| Word | When |
|---|---|
| **not judged** | over 5% of the listed places (Wanderland: capture groups) lack a prediction from one of the four models. None of the set's numbers is printed |
| **refuted** | upper bound of c_place (half 1) or of c (half 2), without ruler correction, below .25. This counts even if all marks hold |
| **holds** | M1, M2 and M3 |
| **not shown** | everything else |

| The two sets | Ending |
|---|---|
| no run (causes: slot WHY) | **E** |
| holds + holds | **A** |
| holds + not shown, or holds + not judged | **B** |
| holds + refuted | **C** |
| neither holds, at least one refuted | **D1** |
| neither holds, none refuted | **D2** |

A ruler bound above .025 always leads to E. There is no way round it.

# 2. Slots

W = Wanderland, T = TruckScenes. **R** = the refuted set, **X** = the set that holds, **Y** = the other one. If both sets have the same word, the first letter is Wanderland and Y is TruckScenes; in D2, X and Y are always Wanderland and TruckScenes. "{{C X}}" is the value of c on set X.

| Slot | Filling |
|---|---|
| NAME | "Wanderland" / "TruckScenes" |
| PLACE | W: "indoor and outdoor places in New York City and Jersey City, centre cuts of fisheye photos from a hand-held scanner, {{RANGE W}}". T: "roads in southern Germany without motorways, mostly rural, photographed by the two front cameras of a truck, {{RANGE T}}" |
| RANGE | ".5 to 30 m" / "2 to 80 m", less the bands that were cut before the run |
| N | W: "{{n}} capture groups". T: "{{n}} places in {{m}} map cells". Units used, never scenes or photos. If some were lost: "{{used}} of {{listed}}" |
| C, CP, RK, CK | c; c_place; rank correlation; c with the true camera. Always "value [lower, upper]" |
| CUT | "x to y% [lo, hi]", how far the root mean square error of the two lines' average lies below their pooled error. x: from c as measured. y: from the lowest corrected c of M3. lo: lower end of the interval of x. hi: upper end of the interval of y |
| HALF | half 1: "less than a quarter of the two lines' squared size error from place to place is shared (c_place = {{CP}})". Half 2: "less than a quarter of the two lines' squared size error is shared, so the root mean square error of their average lies more than 20.9% below their pooled error, where 29% is expected from unrelated errors with zero mean (c = {{C}})". Both: the two joined by ", and " |
| P | share of places without a prediction, in % |
| OUTCOME | "was not shown" / "was not judged, because {{P}}% of its places lacked a prediction" |
| TITLEWORD | "Not Shown" / "Not Judged" |
| AGREE | if M1 and M2 hold, half 1 is not refuted, and M3 fails or half 2 is refuted: "The lines agree from place to place; their set averages are {{a}} and {{b}}; the root mean square error of their average still lies {{CUT}} below the pooled error. This is not a pass." |
| OFFSET | if only M3 holds: "This is possibly one common offset on this camera." |
| ALLHOLD | if a refuted set also meets all marks: "The three conditions hold here as well, because the whole interval of {{c_place / c / both c and c_place}} lies between .15 and .25. By our rule the refutation counts." |
| SHORT | for a set that is not shown, one sentence per mark that fell short: "The lower bound of {{M1: the place part after correction for the ruler / M2: the rank correlation / M3: the smallest corrected c}} was {{value}}, and .15 was needed." |
| TAU | τ_total of the set, as registered |
| WHY (ending E) | one part per cause and set, joined by "; and ": "the upper bound of our ruler error was {{TAU}} on {{NAME}}, and we had set .025 as the limit" / "we could check the ruler at only {{n}} separate {{capture groups / places}} of {{NAME}}, and we had set 20 as the minimum" / "after the depth checks {{NAME}} had only {{n}} separate {{capture groups / map cells}}, and we had set {{60 / 30}} as the minimum" |

- **"If" means always.** A sentence with a condition is printed whenever the condition is true, and never otherwise.
- **Digits.** Every bound that is compared with .15 or .25 is taken from the result file and gets three digits if it lies within .005 of the limit. The screen rounds to two digits and is never used.
- 20.9% is the cut at c = .25: 1 − √(1.25/2) = .2094, rounded down.

**Sentences per set.** They are the only text that depends on the word of a set.

| Slot | Word | Text |
|---|---|---|
| BRIEF | refuted | "On {{NAME}} ({{N}}) {{HALF}}." |
| BRIEF | not shown | "On {{NAME}} ({{N}}) it was not shown (c = {{C}})." |
| BRIEF | not judged | "On {{NAME}} it was not judged, because {{P}}% of its places lacked a prediction." |
| FULL | refuted | "On {{NAME}}, {{PLACE}}, {{HALF}}. Here c is {{C}}, c_place {{CP}} and the rank correlation {{RK}}. {{AGREE}} {{OFFSET}} {{ALLHOLD}}" |
| FULL | holds | "On {{NAME}}, {{PLACE}}, c is {{C}}, c_place {{CP}} and the rank correlation {{RK}}. All three conditions hold. The root mean square error of the average lies only {{CUT}} below the pooled error of the two lines, not the 29% expected from unrelated errors with zero mean." |
| FULL | not shown | "On {{NAME}}, {{PLACE}}, c is {{C}}, c_place {{CP}} and the rank correlation {{RK}}. The claim was not shown there. {{SHORT}} {{AGREE}} {{OFFSET}} This neither shows nor refutes the claim." |
| FULL | not judged | "On {{NAME}}, {{PLACE}}, the claim was not judged, because {{P}}% of its places lacked a prediction and 5% was our limit. We print no number for it." |

**Fixed for all endings**
- **Order:** a refuted set first; in B the set that holds first; otherwise Wanderland first. Table 2 always has Wanderland first.
- **No reasons.** None is given, not even a possible one. OFFSET is the only exception.
- **Section 9 of the plan:** every row goes into Table S1, for both sets, whatever it shows. No row is quoted elsewhere, except in Table 2 and its notes. The makers' straightened photos of Wanderland are such a row: numbers only, no marks. The row on the wide originals has no sentence yet; it gets one before registration (D69, D70).
- **The controls (section 9a):** no row is quoted in the text. {{CONTROLS_NEW}} is always "Tables S2 and S3 give every row for both sets, as measured and with the truth moved nearer and farther." For a set that was not judged, add "No table for {{NAME}}: it was not judged."
- **One word for one thing:** the measure is "below the pooled error" or "cut". Never "gain", "helps" or "pays" for the two lines.
- **Unused on purpose:** "nearly", "trend", "promising", "consistent with our claim", "failed only because", "open" for a set.
- **A candidate method** scored in the same run is named only in the supplement, unless its wording for pass and fail is added here before the run.

# 3. Text that is the same in all endings

**Abstract, opening.** Models that predict metric depth from one photo get the shape of a scene mostly right and its size often wrong, and their failures are known to fall partly on the same benchmark photos. We ask how much of the signed *size* error two separately developed lines of models (MoGe: MoGe-2 and MetricAnything; Uni: UniDepthV2-L and UniK3D-L) share from place to place, and what that costs when they are averaged. Both lines start from the same kind of image encoder and share all real training sets of MoGe-2, so we expected some sharing.

**Abstract, the test (A to D2).** We test it with the camera unknown, on two sets of places with laser depth that the model papers we could read do not name, with a rule that was fixed before we ran any model on these photos. Our claim was that on both sets the lines share part of this error, so that the root mean square error of their average lies less far below their pooled error (both lines taken together) than the 29% expected from unrelated errors with zero mean. The shared part c is 1 for equal errors and about 0 for unrelated ones.

**Abstract, end.** On 70 other places from three data sets that were new to us, a fixed average of four public models had 16.5% [5.2, 27.6] less size error than the model we had named in advance [F]; over the best single model there the gain was 8.1% [−8.2, 21.1]. [P] We also suggest a control for reports of progress: on seven benchmarks, with the camera unknown, moving every prediction of MoGe-2 4% farther, a number fitted on other photos, cuts its size error by 7.6% [5.0, 10.4]; with the true camera the same step makes it worse. [E] A size network that we trained failed its test: over that constant it gained only 3.8% [−1.3, 8.4]. [E] We claim no new method.

**Contributions 2 and 3, sections 1 to 4, 5.1, 5.3 to 5.5, limits.** As in the draft, except the lines in section 10 below.

**Table 2 (A to D2).** Wanderland first. The last column has only the four words of the key, for a refuted set with "half 1", "half 2" or "both halves". A set that was not judged has "not judged" in every cell.

| Set | Units used | Set averages, MoGe line / Uni line | c | c_place | Rank correlation | Lowest bound of conditions 1 / 2 / 3 (.15 needed) | Upper bound of c / c_place (refuted below .25) | Cut below the pooled error, % | Against the MoGe line alone, % | Against the Uni line alone, % | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|

**Notes under Table 2.** The cut is a range because a ruler error raises c: the first value comes from c as measured, the second from the smallest corrected c. It is measured against both lines taken together, not against the better line; in the two columns after it, a minus sign means that the average is worse than that line. A unit of Wanderland is a group of scenes recorded without a gap of more than 60 minutes. {{CAMNOTE}} {{FARNOTE}} None of this changes the result. The other rows that we had listed beforehand are in Table S1.

| Slot | Filling |
|---|---|
| NOTES | the paragraph above. If neither set was judged, only: "Neither set was judged, so the table holds no number." |
| CAMNOTE | "With the true camera, c is {{CK}} on {{NAME}}." One part per judged set |
| FARNOTE | "Without the depths from 40 to 80 m, {{no condition changes / condition(s) {{M}} would change}} on TruckScenes. No second laser checks the truth from 40 to 80 m." / if this band was cut before the run: "Depths from 40 to 80 m were left out on TruckScenes, because our ruler check there was not good enough." Left out if TruckScenes was not judged |

**Conclusion, end.** A fixed average of four models had 16.5% [5.2, 27.6] less size error than the model we had named in advance, on photos that were then new to us. [F] It is not shown to beat the best single model there (8.1% [−8.2, 21.1]). [P]

Two suggestions rest on photos seen before. When averaging, look for a second model of similar accuracy whose errors differ; another model of the same line added less over the pair's mean. [E] When reporting progress in size, show the baseline with one constant fitted elsewhere, and both models with the true camera. Of 18 published runs, five had less size error than MoGe-2 with an interval above 0, two still did against MoGe-2 plus the constant, and none did with the true camera. There the largest Depth Pro 2 kept 8.8% [−6.0, 21.0], so a real lead is not ruled out. [E]

We looked for a method that reads size better and did not find one. That is not evidence that none exists.

# 4. Ending A: holds on both sets

**Title.** Two Lines of Metric Depth Models Share Part of Their Size Errors from Place to Place on Wanderland and TruckScenes

**Abstract.** With the camera unknown, two separately developed lines of open metric-depth models (MoGe and Uni) share part of their size errors from place to place, in sign and size, on both sets: Wanderland (centre cuts of fisheye photos from a hand-held scanner, {{N X}}, c = {{C X}}) and TruckScenes (the two front cameras of a truck, {{N Y}}, c = {{C Y}}). The root mean square error of their average therefore lies only {{CUT X}} (Wanderland) and {{CUT Y}} (TruckScenes) below the pooled error of the two lines, not the 29% expected from unrelated errors with zero mean. This does not say that averaging beats the better line. [F]

**Contribution 1.** A test, fixed in advance, of how much signed size error two model lines share from place to place, at new places with laser depth. The claim holds on both sets, with one kind of camera each.

**Heading.** Two lines at new places: the claim holds on both sets

**5.2.** With the camera unknown, two separately developed lines of open metric-depth models (MoGe and Uni) share part of their size errors from place to place, in sign and size, on two laser-measured sets that the model papers we could read do not name. The root mean square error of their average therefore lies only {{CUT X}} (Wanderland) and {{CUT Y}} (TruckScenes) below the pooled error of the two lines, not the 29% expected from unrelated errors with zero mean. [F] (Table 2)

On Wanderland, {{PLACE X}}, c is {{C X}}, c_place {{CP X}} and the rank correlation {{RK X}}. On TruckScenes, {{PLACE Y}}, c is {{C Y}}, c_place {{CP Y}} and the rank correlation {{RK Y}}. [F]

We say nothing about other cameras, further lines, or the cause. A shared error does not show that the photo lacks the information.

**Conclusion.** At new places of two kinds, with the camera unknown, two separately developed lines of metric depth models shared part of their size errors from place to place (Wanderland: c = {{C X}}; TruckScenes: c = {{C Y}}). The root mean square error of their average lay only {{CUT X}} and {{CUT Y}} below the pooled error of the two lines, not the 29% expected from unrelated errors with zero mean. [F] Two sets and two lines do not make a law. The next useful test is a third line that shares neither encoder nor training photos.

**Limit.** holds on both

# 5. Ending B: holds on one set, not shown or not judged on the other

**Title.** How Much Size Error Do Two Lines of Metric Depth Models Share? Shown on {{NAME X}}, {{TITLEWORD Y}} on {{NAME Y}}

**Abstract.** On {{NAME X}} ({{N X}}) the lines share part of this error, in sign and size (c = {{C X}}), while on {{NAME Y}} this {{OUTCOME Y}}. On {{NAME X}} the root mean square error of the average lies only {{CUT X}} below the pooled error, not 29%. The claim needed both sets, so it is not shown. [F]

**Contribution 1.** A test, fixed in advance, of how much signed size error two model lines share from place to place, at new places with laser depth. The conditions hold on {{NAME X}}, while on {{NAME Y}} the claim {{OUTCOME Y}}. The claim needed both sets, so it is not shown.

**Heading.** Two lines at new places: shown on {{NAME X}}, not on {{NAME Y}}

**5.2.** With the camera unknown, the two lines share part of their size errors from place to place, in sign and size, on {{NAME X}}, while on {{NAME Y}} this {{OUTCOME Y}}. The claim needed both sets, so it is not shown. [F] (Table 2)

{{FULL X}} [F]

{{FULL Y}} [F]

One passing set is weak evidence: when we redrew exposed sets as if they were the new ones, at least one of the two passed in about 7 of 10 runs at a ruler bound of .02 and in about 6 of 10 at .025. [E, P] So the result stands for {{NAME X}} and its camera only. We do not say that the two lines share size error in general.

**Conclusion.** With the camera unknown, two separately developed lines of metric depth models shared part of their size errors from place to place on {{NAME X}} (c = {{C X}}), while on {{NAME Y}} this {{OUTCOME Y}}. On {{NAME X}} the root mean square error of their average lay only {{CUT X}} below the pooled error of the two lines, not the 29% expected from unrelated errors with zero mean. The claim needed both sets, so it is not shown. [F] One passing set is weak evidence.

**Limit.** {{holds on one and was not shown on the other / holds on one and was not judged on the other}}

# 6. Ending C: refuted on one set, holds on the other

**Title.** Our Claim about Size Error Shared by Two Lines of Metric Depth Models: Refuted on {{NAME R}}, Held Only on {{NAME X}}

**Abstract.** The general claim is refuted: on {{NAME R}} ({{N R}}) {{HALF R}}. On {{NAME X}} alone ({{N X}}) all three conditions hold (c = {{C X}}), and the root mean square error of the average lies only {{CUT X}} below the pooled error, not 29%. [F]

**Contribution 1.** A test, fixed in advance, that refutes our general claim: on {{NAME R}} {{HALF R}}. On {{NAME X}} alone all three conditions hold.

**Heading.** Two lines at new places: the claim is refuted on {{NAME R}} and holds only on {{NAME X}}

**5.2.** The general claim is refuted, with the camera unknown. {{FULL R}} [F] (Table 2)

The conditions hold on {{NAME X}} only. {{FULL X}} [F]

One passing set is weak evidence: when we redrew exposed sets as if they were the new ones, at least one of the two passed in about 7 of 10 runs at a ruler bound of .02 and in about 6 of 10 at .025. [E, P] The two sets differ in place, camera, range and laser. The test cannot say which of these matters.

**Conclusion.** We had claimed that, with the camera unknown, two separately developed lines of metric depth models share part of their size errors from place to place on both sets. The general claim is refuted: on {{NAME R}} {{HALF R}}. All three conditions held on {{NAME X}} only (c = {{C X}}), and one passing set is weak evidence. [F]

**Limit.** is refuted on one and holds on the other

# 7. Ending D1: refuted, and holds nowhere

**Title.** Our Claim about Size Error Shared by Two Lines of Metric Depth Models Is Refuted at New Places

**Abstract.** The general claim is refuted: on {{NAME R}} ({{N R}}) {{HALF R}}. {{BRIEF Y}} [F]

**Contribution 1.** A test, fixed in advance, that refutes our own claim that two model lines share part of their size error from place to place and that averaging them therefore brings less. On {{NAME R}} {{HALF R}}. {{BRIEF Y}}

**Heading.** Two lines at new places: the claim is refuted

**5.2.** The general claim is refuted, with the camera unknown. {{FULL R}} [F] (Table 2)

{{FULL Y}} [F]

We had written the claim after seeing exposed photos, although two of those ten sets, KITTI and RELLIS-3D, would have refuted it. [E, P]

**Conclusion.** We had claimed that, with the camera unknown, two separately developed lines of metric depth models share part of their size errors from place to place, and that averaging them therefore brings less. The general claim is refuted: on {{NAME R}} {{HALF R}}. {{BRIEF Y}} [F]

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

**Abstract.** We planned a test on two new sets of places with laser depth, with the camera unknown and all rules fixed in advance. We did not run it: {{WHY}}. We have shown these photos to no depth model, and the question stays open at new places. On seven common benchmarks the shared part c (1 for equal errors, about 0 for unrelated ones) runs from −.32 on KITTI to .69 on iBims-1, and on three of the seven its interval includes 0. [E]

**Contribution 1.** A plan, fixed in advance, for testing this at new places, and a check of the depth ruler that uses no depth model. We did not run the test: {{WHY}}.

**Heading.** The test we did not run

**5.2.** A wrong ruler moves all models together and looks like shared error. We therefore measured it first, on scenes that would never be scored (Table 2). [F]

We did not run the test: {{WHY}}. {{If only one set has a cause: We do not run the other set alone, because the claim was about both.}} We have shown these photos to no depth model. The full plan is published with this paper.

**Conclusion.** We could not test at new places whether two lines of metric depth models share size error: {{WHY}}. On seven benchmarks seen before, the shared part c runs from −.32 on KITTI to .69 on iBims-1. [E] The question stays open at new places.

**Table 2 in E.** Per set: scenes and places used; the change from the stricter filter, from the best fit to photo edges, and from the second laser (trucks only, up to 40 m); the root of the sum of their squares; its upper 95% bound, τ_total and τ_place. "–" where nothing could be measured.

**Not allowed in E:** any sentence on what the test would have shown on these photos.

# 10. The other places in the draft that depend on the ending

| Draft text | A to D2 | E |
|---|---|---|
| Limits: "Our claim {{LIMIT}}." | the line "Limit" of the ending | "Our claim was not tested." |
| 4.2: "The test runs once." | stays | "The test was not run." |
| 5.5: the paragraph from "The run on the new places also gives this comparison" to {{CONTROLS_NEW}} | stays | deleted |
| Caption "Table 2. Two model lines at new places, unknown camera." | stays | "Table 2. Error of the depth ruler, measured on scenes that were never scored." |
| Supplement: "Tables S1 to S3 come from the run" and the rest of that paragraph | stays | deleted |
| Limits: "Only Table 1 and the test of section 4.2 use data that were new to us." | stays | "Only Table 1 uses data that were new to us." |

In A, B and C the failed ideas and sources stay in the supplement (S1, S2). In D1, D2 and E they move into the paper as section 5.6. Nothing else moves.
