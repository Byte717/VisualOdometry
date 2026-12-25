# Review of stage2.py and marks.py as programs
2026-12-24, independent. Mac CPU, made-up images, copies; nothing repaired. `stage2.py` 4312b335c4b1665a, `marks.py` 95e47abe7c71d7b6.

**Verdict:** three faults in `stage2.py` must be cured before `ordinary`, since the file is fixed after it. Every recomputed number was right. The tests are weak: 28 of my 51 planted faults pass.

## Cure before `ordinary`
1. **`words` accepts a changed `marks.py` and a changed freeze file.** The notes say it is refused. `score` did refuse changed marks, `words` did not. With T_B 6 points lower in the freeze file, R1/CP went from 0.774 to 0.738, without a message. *Cure:* `words` takes its plan from `frozen(part)`.
2. **`agreed()` can turn a speed FAILS into UNCLEAR (helps coupling).** The marks builder is right. Tiny net, V1, H 512, W 4,000: points 1, 3, 4 measured, 2 in the same round, so the answer is always "do not agree" (up to W of about 6,800, calculated). H 128 was V1's best on the planted net (quoted), so H 512 may be tried. *Cure:* skip a point without an entry if a later one was measured.
3. **Race models can replace final models.** S18 asks for names "ARM seed S", which the final models have. With five race models named "CP seed 101" to "105", 32 models were scored, not 37, and coupling's accuracy was theirs, without a message. *Cure:* refuse a name that is there twice.

In a cured copy the fast tests pass and the three cases come out right.

## Smaller
4. **Two jobs on `final`:** the second is stopped, but has overwritten the first one's model. `final` finishes, then `models` refuses for good. *Cure:* check the rows before renaming the model.
5. In `check_rules`, "version, no lower target" ends in `or ...get('R1b')`, which is always true there.
6. Nothing checks the 40-hour stop.
7. In two of my three chains random groups got their next H and coupling did not (reserve used up). This hurts coupling; settle builder's question 2 now.

## Planted faults not noticed (28 of 51)
**Bold: helps coupling.** After the last colon: the missing test.
- **Every arm kept or read at coupling's averaging time** (one in each program): arms with different best times.
- Test images through seed 101's map; **every arm gets the score of coupling's model**; half the images: compute two models' accuracy again.
- **Coupling scored every 5 u**: same step for all arms.
- Scoring after W dropped: a target held only by it.
- Own and other half exchanged: stored halves equal the trainer's.
- Lower target, but averaging time, seeds, ratios of the full one: such a plan by hand.
- Step 9.6: A5 forgotten; one left-out measurement ignored: one version not proven, one run with a gap.
- A5 lost before the marks: `proven` false never gives FAILS.
- Edge chosen by seed 1; ordinary training's edge runs not counted; budget from the mean: seeds that disagree, such an edge, skewed work.
- "Test images opened" noted after reading: break off while reading.
- Hours of one seed only: a hand sum.
- **Misses or breakdowns exchanged in print, development misses exchanged, ratio at coupling's setting**; that ratio upside down; CP0 replaced by R0; measuring cost left in: printed lines with unequal arms.
- **"Layers better" and "hint" by the wrong limit**: means and limits on different sides.

## Whole chain, three times
- **Best settings:** my own program gives the same target, W, version and settings; also in 400 made-up worlds, 108 with a lower target.
- **Lower target** (steps widened to 3 and 5 points): coupling missed 4 of 4 in every version. At 3 points it needed 280, 480, 313, 323 u (limit 350), at 5 points 219 to 330, random groups 155 to 213. Stored: 5 points.
- **One word:** UNCLEAR three times, by hand too.
- All 96 test accuracies agree with mine.

The builders' tests pass; their 41 faults are noticed.

## Not checked
GPU, cluster, real images, true test files, a real race, a chain ending in WORKS or FAILS, the chain with the cures, fairness of S1 to S18, Stage 1 numbers in `marks.py`.
