# X11: review of the repaired parts

2026-12-23. Independent reviewer; I wrote none of the plan. Read: SPEC, PLAN, ANSWER_TO_REVIEWS, LEAD_CHECK, both reviews, the owner's message. Nothing trained, timed or downloaded. I ran small random-number toys on the Mac (plain Python, under 30 s each, **made-up numbers**; they show what a rule can do, not what the real net will do).

**Verdict: not ready.** Five text changes are needed (R1 to R5). No new design, no new arms, hours practically unchanged. The marking rules themselves are sound: every outcome gets exactly one word, and I found no way to a false WORKS.

## Are the nine points cured?

| Point | Cured? |
|---|---|
| Fairness B1, B3, B4, B6 | Yes (B1: minor 2) |
| Fairness **B2** (noisy coupling) | **No.** See R1 to R4 |
| Fairness B5 (race, clock) | Yes, except minor 3 to 5 |
| Fairness B7 (one word each) | Yes as a list; two lines can still say FAILS because of the measurement (R4) |
| Novelty B1 | Yes |
| Novelty B2 (four numbers, one page) | Numbers yes; page: minor 9 |

## Blocking

**R1. The weights in 5.2 are wrong as written.** "Reweighted by the inverse probability" means 1/(p_c |e_c - p|^2). That loses the factor p_c, so unlikely labels dominate. The right weight is 1/|e_c - p|^2. The text also does not say that a product K_i K_j gets the weight of both draws **once**. Toy, correlation with the exact q: right weight 0.95 to 0.97; as written 0.24 to 0.54; right weight put on each K in full 0.50 to 0.90. With the right weight, products of two draws made inside one half are correct, if draws are independent.
- **Change** "and all products are reweighted ... do not change" to: "Draws are independent, with replacement. The weight of a draw is w = 1/|e_c - p(x)|^2 (model probability divided by draw probability; constant factors cancel in q). It is applied once: scale the output error p - e_c of each draw to length 1 before the backward signal. Then K_i K_j carries w(x) w(x') and S_i S_j carries w(x), and their expected values keep their proportions." Exact blocks (Stage 0 check 4, Stage 1c): also leave out pairs of an image with itself. Stage 0 check 4: use enough draws that noise is small; it tests the code.

**R2. The two halves share their images, so they can agree on noise.** Both halves draw from the same 4,096 images. Late in training a few hundred images carry the gradient, and both halves then use the same ones. The repair step for block coupling takes more draws from the same images, which cannot help. Toy, correlation of q_A and q_B after the repair step:

| Images that count, of 4,096 | halves share images (SPEC) | halves with separate images |
|---:|---:|---:|
| about 3,700 | 0.83 to 0.85 | 0.85 |
| about 300 | 0.89 to 0.91 | 0.50 to 0.66 |
| about 90 | 0.88 to 0.94 | 0.22 to 0.29 |

So the check passes most easily where the measure is worst, and it opens the way to "too even" and FAILS. Stage 1b already says "one half of the images".
- **Change** in 5.2: "The pool **images** are split at random into halves A and B with no image in common; each half makes its own draws and pairs." Repair step: "4 times more pool images (16,384), draws and pairs", about 70 u instead of 60 u (calc; also in sections 4, 8 and 16.6: 140 to 210 u). Stage 1c exact blocks: "on 4,096 **other** images".

**R3. The limits in Stage 1c judge single pairs of units; grouping needs only averages over thousands of pairs.** Sampling noise alone is about 1/sqrt(pairs). The 10% gap can be met only if the mean q is above about 0.22, or 0.11 after the repair (calc). Truly even coupling below that is called "not measured". Toy with real groups (q = 0.10 inside, 0.07 between): correlation 0.41, gap 28%, so "not measured", yet **100% of the units were grouped correctly**; after the repair about 0.73 (calc), still a fail. The owner's idea could stop untested, or pay 4 times the measuring cost for nothing.
- **Change** both rules to: "*Halves agree:* make groups from A alone and from B alone. Extra share = 4 x share of coupling inside the groups - 1, on values before max(0, .) (V3: minus the chance level 1/draws). Own = mean on the half the groups came from; other = mean on the other half. Agree if own is at least 0.1 and other at least 0.8 x own (same clumps twice), or if own is below 0.1 (measured, and flat). *Exact blocks:* 64 live units, 16 from each found group: extra share of the exact coupling at least 0.8 x that of q, or both below 0.1." In the toy this passes the grouped case (0.29 and 0.29) and calls the even case flat (0.06 and 0.00). The limits stay a judgement.

**R4. Two lines can still say FAILS because of the measurement,** although PLAN promises UNCLEAR. (a) Speed line 1 never asks whether the coupling was measured; its FAILS becomes the one word even if grouping is UNCLEAR for that reason. (b) Stage 1c lets a version skip late measurements. The skipped ones are not counted, so "agreed at every measurement" is true and FAILS follows with outdated groups.
- **Change** grouping line 4: "... the halves agreed at every measurement **due** before the target, **and none was left out under Stage 1c** -> FAILS."
- **Change** speed line 1 and step 9.6: "CP misses T in every version -> no race. FAILS if the halves agreed at every measurement due in those runs and none was left out; else UNCLEAR, 'did not reach the target, and the coupling was not measured well enough'."
- **Add** to the fixed sentences: "Version ... was not tested, because its coupling could not be measured." (V1, the owner's wording, and V2 share one measure and would drop out together.)

**R5. PLAN hides a second target.** If the groups miss the target, SPEC 9.6 asks the grouping question 0.5 or 1.0 points lower and can print "grouping WORKS". PLAN gives only one target. SPEC also does not say which settings count then: ranked at T they are nearly all ties.
- **Add** to PLAN under the marks: "If the groups cannot reach the target, speed fails, and I compare the groups at a target 0.5 or 1 point lower and say so beside the word."
- **Add** to 9.6: "All rankings (settings, averaging time, version, R1b, R2, CP0, R0) are redone at that lower target from the same runs, before the first freeze."

## Minor

1. **Planted net, 5.2:** it has four outputs per draw. Say: draw all four labels together, with probability in proportion to (product of the four p) x (sum of the four |e - p|^2), and weight 1/sum. If only one net got a signal per draw, the check would pass by construction.
2. **Stage 1a (ii):** "same counted cost and same bytes as R1" can never hold exactly. Add "apart from the measuring cost and the units that change GPU".
3. **Clock:** the start phase is not in the list. Write "On the clock: everything from the first step of the start phase, except scoring".
4. **9.8:** for CP add the seconds of the coupling and grouping steps that fall before the target. Say that 14 days count from the end of tuning.
5. **Speed FAILS rule:** add "and that rival misses the target in at most 2 of the 20 runs", as in the grouping rule.
6. **Stage 1c:** say which measurements a late failure removes: all at or after that many u.
7. **PLAN, table of marks:** "or the target is not reached" should be "or the groups miss the target already in tuning"; 3 misses in the race are UNCLEAR in SPEC. "I report it too" needs "unless its coupling cannot be measured".
8. **PLAN, hours:** the rows add up to 30.5, not 34. Write "Final seeds: 7.5; 3.3 more if grouping works; 4.2 more if the seeds scatter a lot". Without a grouping win but with extra seeds it is 31, not 27.
9. **PLAN, promise:** SPEC goes on after the 4-hour report unless the owner objects. Say "then I go on unless you stop me". My print at 10 pt with 15 mm margins ran onto a second page (line spacing was my choice); print it again after the edits. Explain "data-parallel" (all GPUs share every step), "seeds" (repeats with another random start) and "race" (timed runs on 4 GPUs).

## Second look (SPEC third version, rewritten PLAN)

**SPEC: ready.** R1 to R5 and the nine minor points are cured in the text, and I found no new contradiction inside it. PLAN's hours fit SPEC (4 + 13 + 10 + 7 + 4 = 38).
**PLAN: not ready yet.** The rewrite dropped or changed four things, so the owner would approve something other than SPEC does. With these four sentences in, it is ready and needs no further review by me.

1. **Simulated groups are no longer mentioned.** "Each GPU trains one group" is true only in the 4-GPU runs. Add under "Reported for every method": "In tuning and in the final runs one GPU trains the four groups in turn, which gives the same result. Real parallel times come only from the runs on 4 GPUs."
2. **The word for a stopped test is gone.** SPEC puts it first; "the worse word counts" would turn a stop at the cap into FAILS if speed had already failed. Write: "You get a word for each question and one overall: 'stopped, not finished' if the test is cut short, otherwise the worse word."
3. **"Always" UNCLEAR is not what SPEC does.** If the groups beat random groups, SPEC says WORKS even when the halves disagree. Write: "**UNCLEAR:** anything else. If the groups lose to random groups or miss the target, and the coupling could not be measured well enough, that is UNCLEAR, not FAILS."
4. **FAILS reads looser than SPEC.** Row 1: "A 10% advantage over **at least one kind of** random groups is ruled out". Row 2: "A 10% advantage **over at least one rival** is ruled out, accuracy is **shown to be more than 0.3 points** worse, or the groups miss the target already in tuning".

Minor: "Already known" no longer says that networks have been trained in parallel groups before. Add: "and, in networks, parallel groups by layer or by position (2024, 2025)". After "tested fairly against random groups" add: "A new combination, not a new principle."
