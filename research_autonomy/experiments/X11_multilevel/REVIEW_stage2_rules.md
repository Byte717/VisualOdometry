# Review of stage2.py and marks.py against the rules
2026-12-24, independent. `stage2.py` 4312b335c4b1, `marks.py` 95e47abe7c71. Made-up numbers only.

**Verdict: do not start `ordinary` yet.** The marks follow the text. Five points need a repair first, because `stage2.py` is locked once `ordinary` has begun. Two harm coupling groups (CP), one spares them a FAILS, two leave a door open.

## Blocking
1. **CP goes without a value its rivals get** (`edges`, S6). SPEC 9.5: the next value "for any arm". The order is R1, R1b, LS, then CP. If the best rate and H lie at the edge for all, as in Stage 1a (rate 3e-3 everywhere, V1 most accurate at H 128), R1, LS and R2 get H 512 and CP does not. Made-up runs where random groups need 20% more work at *every* equal setting: ratio 1.043, word **FAILS**; with a larger reserve, WORKS. `words` does not say so. *Cure:* H 512 for CP, R1, R1b and R2 together or for none; or a larger reserve (at most 64 edge runs, calculated), agreed before `tune`; print NOT ADDED beside the word.
2. **At a lower target R2 is tuned better than CP** (`more`). SPEC 9.6: rank again "from the same runs". CP and R1 chose what goes on at T; R2, R0 and CP0 choose it, and their next values, at the lower target. Made-up runs with three identical arms: R2/CP = 0.662, R1/CP = 1.000. R2 must be beaten too, so CP cannot win. *Cure:* in `more`, T = `t['aim']['devA']`. Tried: 1.000.
3. **A measurement that was never due counts as disagreement** (`agreed`). With V1 at H 512 one round is 1,497 u; for every W from 4,000 to 6,800 u (calculated) the points at 10 and 25% fall into one round. Perfect halves then give speed UNCLEAR, "not measured well enough", instead of FAILS. V1 with long rounds was the most accurate in Stage 1a. *Cure:* judge the points that have an entry, at least one.
4. **`words` does not check `marks.py`.** After scoring I changed the 1.10 to 1.00: FAILS became WORKS, exit 0. *Cure:* call `frozen(part)` in `words`.
5. **Race models can replace the Stage 4 models.** S18 wants names "ARM seed S"; `models` then overwrites "CP seed 101" silently, and the grouping question gets the accuracy of the race setting. *Cure:* refuse equal names; call them "CP race seed S".

## Smaller
6. Edge of ordinary training: a next value that is the most accurate but slow does not get four seeds, though step 1 says so. The target is then too low, in favour of the groups (made-up: 0.5 points).
7. A5 says "never FAILS, neither on grouping nor on speed"; `speed_word` gives FAILS after a lost race. No effect: both measures passed.
8. If all CP runs break down at one measurement, the files disagree. The text asks for agreement at every measurement due: UNCLEAR.
9. At a lower target another version can win; R1 may have next values there, CP not.
10. Two `score` jobs in the same instant both open the test images. Create the mark file with mode `x`.
11. Not printed: broken-down runs beside a speed FAILS from step 9.6; share of images stopped by the floor (A3).

## Builders' choices
Accept S1 (with cure 2), S2 to S5, S8 to S17, S7 with cure 3. Not S6 and the names of S18. S10 harms nobody. If step 6 rules out the race, its 12 runs may go to edges: the SPEC gives the reserve to both. `marks.py`: all readings acceptable; "too even" by the clumpiness of Stage 1b is right, that is where the SPEC defines it.

## Checked and right
- My own program from the text agrees with `settle` in 150 of 150 random cases and with the words in 400 of 400.
- Runs per arm, seeds, ties, misses, W, T, averaging time, R1b, freeze; dev-B stays out of tuning.
- A second `score` is refused, also with summary and rows deleted.
- The planted-net numbers match the stored rows.

## Not checked
Real training, GPU, the race, reading the true test files, the frozen engine, clumpiness 2.12 and 2.24.
