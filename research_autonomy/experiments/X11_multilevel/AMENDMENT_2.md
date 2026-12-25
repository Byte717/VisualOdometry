# X11, Amendment 2 to SPEC.md: the reserve of tuning runs

2026-12-24, by the lead, **written before the first tuning run on the real images,** changed after `REVIEW_amendment_2.md`, still before it. Known at this moment: all of Stage 1 (planted net, single rounds). `SPEC.md` stays as approved; where this page differs, this page counts. **Part B1 needs the owner's yes (SPEC 13, e) and has not got it yet.**

## Why
SPEC 9.5 says: if a best rate, H or batch size lies at the edge of its grid, "add the next value once, for any arm", and gives a reserve of 40 runs for this and for the race settings. Both cannot always hold: if most arms lie at an edge, 40 runs are too few. Then some arm goes without its best setting. The reviews showed on made-up numbers that this can turn the word around, in both directions:
- coupling groups go without: a true gain of 20% was called FAILS;
- random groups go without: no gain at all was called WORKS (ratio 1.20 in place of 1.00).

## B1. Size of the reserve: 84 in place of 40, if the owner says yes
- 84 always fits (calculated, and shown by a test in which every arm lies at every edge): ordinary training 8, rate and H of R1, R1b, LS, CP, CP in the version of R1b, R2 and LY 56, R0 and CP0 8, race settings 12.
- **New for coupling groups:** they get their next values also in the version in which random groups are best (R1b has them there already). If the test goes on at a lower target (SPEC 9.6), it may go on in that version, and coupling groups would otherwise be the only ones without. This can help coupling groups; it gives them nothing that random groups do not have.
- **If the test goes on, at a lower target, in a third version** (neither the best one of coupling groups nor that of random groups at the full target), nobody gets next values there: neither R2 nor R0 or CP0. Otherwise R2 alone would have had them. In the reviewer's random worlds coupling groups lacked a value that R2 had in 32, 13 and 19% of the cases before this cure and in 6, 4 and 3% after it, about as often as the other way round. This rule holds for a reserve of 40 too.
- **Cost:** at most 44 more runs, about 0.3 to 0.9 GPU hours (calculated from measured seconds per run). The cap of 40 hours stays.
- No rule for marks, limits, seeds or target changes. The number of final seeds is calculated from the runs and may differ a little.

## B2. If the owner says no: 40, and WORKS is barred where it would be too easy
- With 40, the next H goes to all arms that ask for it or to none.
- If R1, R1b, R2 or LS then goes without a value it asked for, the question it counts in cannot get WORKS; it gets UNCLEAR with the reason. `stage2.py` stops before the freeze until `marks.py` holds this rule. It can only make WORKS harder.
- The other way round: if coupling groups go without a value they asked for, grouping FAILS becomes UNCLEAR with the reason. Both rules go into `marks.py` before the freeze.

## B3. The answer comes before it can be steered
The parts `ordinary`, `target` and `tune` are the same with 40 and with 84 and are covered by the approved plan, so they start now. The part `edges` refuses to run until the owner's answer is stored (`reserve.json`). **Until then the lead tells the owner no tuning result**, so that the answer cannot hang on it. Without an answer the test waits there. `reserve.json` is committed as soon as it is written and not touched again.
**The same waiting point serves a second question.** With each kind of group at its best setting, right groups saved nothing in the planted net (-3.7%, one-sided limits -31 to +18%; found by the check of the Stage 1 report). The rule of SPEC 8 looks at every H alone and is met (18.2%); the plain words of `PLAN.md` can be read the other way. So the owner is asked whether the test goes on at all.

## B4. Readings of the SPEC accepted by the lead, before the first run
- **The step "edges" runs before "more"** (step 5 before step 4), because step 4 needs the version and the H that come out of it.
- **The edges of ordinary training are run before T and W are fixed.**
- **An ordinary run that misses the target within its 3,900 u is not repeated at W** and counts as a miss. This can hurt slow settings with large batches, which matter only in the race; the report says so.
- **"Too even"** hangs on the clumpiness measured in Stage 1b (2.12 and 2.24), so this sentence cannot come.
- **What goes on to four seeds is chosen at the full target for every arm,** also if the test later goes on at a lower one.
- The other choices of the builders are in `NOTES_build.md`.

## Known gaps, not cured
- CP0 and R0 have no number for the share of images stopped by the floor (Amendment 1, A3): the frozen engine stores it only with the leader step on. It touches no mark; the report says "not recorded".
- `words` does not notice if `score.1.json`, or `edges.1.json` where the test ends there, is changed later. Both are committed as soon as they are written.
- The 40-hour cap is checked by hand before `final`.
