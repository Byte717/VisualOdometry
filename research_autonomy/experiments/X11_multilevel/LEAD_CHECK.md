# X11: the lead's check of the repaired plan (17:10 EST, 2026-12-23)
The lead wrote the brief, not the plan. Read: PLAN, SPEC, both reviews, the answers.
**All nine blocking points are carried out in the text:** shuffled-coupling check is now an exact structural check (8, 1a); coupling measured on two halves and against exact blocks on the real net, with a fixed repair step (8, 1c); random's own best version must be beaten too (6); one ranking rule by work to target for every arm, target from the most accurate setting (9); race settings by seconds for all arms and a written clock rule (9.8, 10); test images scored once, race on dev-B only (11); ordered list of outcomes (12); nearest prior work corrected, 1994 and 2016 papers added; one page with the four numbers the owner asked for.
**Recomputed with own code:** 9,856,458 weights; one unit 13.88 billion multiply-adds; exact step .727, cut step .199, ceiling 1.375; 274 tuning runs; hours 26.6 / 33.9 / 38.1. Chance of each verdict (n = 20, two random arms, 3,000 draws): no gap: FAILS 95 / 65%; 10% gap: WORKS 34 / 29%; 20% gap: WORKS 99 / 87% (spread .15 / .25). Same as the table in section 11.
**Changed by the lead:** a report to the owner after Stage 1, about 4 GPU hours in; the table of hours shows that part on its own line.
**Known limits, accepted:** the time per run is a guess until Stage 0; a true gain near 10% cannot be settled; four free GPUs in one node may take days.

## Correction (17:20 EST)
**"All nine blocking points are carried out" was wrong for one of them.** The noisy coupling (fairness B2) had been answered in the text, but the answer had faults that I did not see: a wrong weight for the draws, halves that shared their images, limits that judged single pairs of units, and two lines that could still say FAILS because of the measurement. A third independent review found them (`REVIEW_repair.md`, R1 to R5). I checked its first three points with my own made-up numbers (`lead_toy.py`, `lead_toy.txt`):
- Correlation with the exact coupling: .95 and .94 with the right weight, .75 and .30 as the text had it.
- Late in training, halves that share images agree better (.95) than halves with separate images (.88), so sharing hides noise. The effect is smaller here than in the reviewer's numbers.
- Groups that are 100% right have halves that correlate by only .41: the old limit of .8 would have ended the test as "not measured".
All five points and the nine smaller ones are now in `SPEC.md` (third version) and `PLAN.md`. Marks, hours and the cap did not change. `PLAN.md` now also names the lower target used when the groups miss the main one.

**17:21 EST, second look by the same reviewer:** `SPEC.md` ready. In `PLAN.md` four sentences of the lead's rewrite differed from the specification; the reviewer's exact wording is in, and by that review the page is ready. `PLAN.pdf` is the same text on one page.
