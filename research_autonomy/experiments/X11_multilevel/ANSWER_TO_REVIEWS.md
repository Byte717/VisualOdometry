# X11: answer to the two reviews

2026-12-23. Files changed: `PLAN.md`, `SPEC.md`, `PRIOR_WORK.md`. Nothing was run, trained, timed or downloaded except papers; I only did arithmetic. The repaired text has **not** been reviewed again.
All 9 blocking points are carried out. Where I did something else than asked, it says **"differs"**.

## Fairness review: blocking

| Point | What was done | Where |
|---|---|---|
| **B1** shuffled-coupling check fails by chance | Now exact checks only: same sizes, cost, bytes, and the share of true coupling inside the groups like that of random splits. **Differs:** "like" means within 5 spreads of 200 random splits, since a random split is never exactly average. No work ratio is computed at all. The planted net now has its target rule, 3 rates, budget, seeds and hours (91 short runs, about 1 hour) | SPEC 8, 13 |
| **B2** coupling may be noise late in training | New Stage 1c before tuning: halves against each other, and against exact blocks of 64 units, at all four save points on the real net. "Too even" may be said only if the halves agree. If no version can be measured: UNCLEAR. FAILS also needs agreeing halves in the final runs. **Differs:** the first repair (draws in proportion to the output error) is built in from the start instead of waiting for a failure; it costs about 3 u. The second repair (4 times more pairs, charged) stays as the ladder. The limits 0.8, 0.9 and 10% are my judgement | SPEC 5.2, 8, 12 |
| **B3** random's best version could be left out | R1 in its own best version (R1b) always joins if it differs, must be beaten, and gets the same number of seeds | SPEC 6, 7, 11 |
| **B4** "best setting" undefined | One rule for all arms: least work to target. Target from the most accurate setting; W_OR from the cheapest; the fastest setting of each batch size is kept. **Differs a little:** only ordinary training needs a provisional target on seed 1; the other arms start later and use the real one | SPEC 9 |
| **B5** uneven race, undefined clock | Race settings by seconds, same rule for every arm; clock rule written; grouping on the GPU with its own time line; 20 seeds. Left over: CP has 4 candidate settings, the rivals 6 (listed as a handicap) | SPEC 9.8, 10, 12, 16 |
| **B6** test images used twice | One scoring only. Race settings are frozen and their models trained (at most 80 runs, 3.3 h) before it; the race uses dev-B | SPEC 2, 11 |
| **B7** outcomes without exactly one word | Ordered "first line that fits" lists for both questions and for the one word; a stop comes first; misses at most 10% of seeds, rounded down; V1 would be raced too; both words always printed; `PLAN.md` says the same. Added: 14 days as the limit for waiting for 4 GPUs | SPEC 12, PLAN |

## Fairness review: minor

1. V1 will probably drop out by cost: said in PLAN; random / coupling is reported for all three versions. 2. Same rate and H on both sides: reported. 3. Three averages (30, 100, 300 u), chosen per arm. 4. Dead units: q = 0, counted, left out of the 95% check. 5. Edge rule now covers H and batch size; the fixed group batch is listed as a handicap. 6. Stage 4 may go before Stage 3. To make that safe, Stage 0 now also compares four processes with groups in turn. 7. and 8. Said in PLAN (groups in turn on one GPU; the power is a guess). 9. Sentence about layer groups added. 11. Sentence on Adam corrected. 12. Ratio without the start phase added. 13. Settings with misses are left out of the spread. 14. Random split numbers (88 to 97 cycles) added to SPEC 8; `design_mechanism.md` itself was not edited, it is a source file. 15. Missing Python environment noted in SPEC 13.
- **10, differs.** The reviewer is right that only work really done may be charged, and that a plain GPU product does all of it. But computing the symmetric product in 8 blocks and only the upper part is easy and really does 36/64 of the work. So the plan does that and charges it: about 19 u (block) and 16 u (move) with the new draws; the full product would cost about 29 and 22 u (calc).
- **Added by me:** the ratio without the cost of measuring is reported beside the marked one. Up to the target that cost may be 4 to 6% of the work, and more after a repair, so it could eat a small gain alone.

## Novelty review: blocking

- **B1, done.** I opened the 1994 record (abstract), the opening pages of Solodov 1997, both 2016 papers, the 2014 paper and the method part of Lee 2024. They say what the reviewer reports. The 1994 search includes the current point, so it covers the same space as our leader step. PRIOR_WORK has the new rows 0a and 0b, a link for the 2014 paper, a corrected row 1 and a new "What is new"; SPEC 5.6 cites 1994; PLAN uses the new wording.
- **B2, done.** PLAN names the four numbers and has 45 lines. It prints on one page (Letter, 10 pt, 15 mm margins; checked). **Differs:** at 11 pt it would still need a few lines of a second page; cutting more would drop the marks or the limits of the test.

## Novelty review: minor

1. Citing papers: recorded as checked by title only, in PLAN too. 2. Numbers of Lee split by kind of net and credited to all three parts. 3. "Known to be unstable" replaced. 4. Measuring, "no higher levels" and "leader = a direction" are in PLAN. 5. "20% gap" is one wording now; the table in SPEC 11 gives the saving beside it (20% more = 17% saved). 6. "20 new seeds (up to 40)". 7. Both words always printed. 9. The 1994 idea (each GPU may also move the other groups along one direction) is first in the list of untried versions, SPEC 15. 10. Rows 2, 3, 8 and 26 corrected; I checked rows 2 and 26 in the papers.
- **8, partly.** Layer-parallel and independent subnet training are covered in PRIOR_WORK, not in PLAN; there was no room on the page.

## Hours after the repair (calc, nothing timed)

About 27 h if grouping does not work, 34 h if it does, 38 h in the worst case. The cap stays at 40 h. It is tight: if the timed runs of Stage 0 are slower than 2.5 minutes, the owner is asked before tuning starts.
