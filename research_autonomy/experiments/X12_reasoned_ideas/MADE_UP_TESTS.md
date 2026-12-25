# X12 Stage A: tests on made-up data, before the real run

Written 2026-12-23, 21:45 EST, by the agent that compared the two programs and wrote neither of them. Rules: `SPEC.md` (D100, sha256 149e840dfa7b1bae..., unchanged). Paths are relative to the repository root.

**What is what.** Every number below was *measured here on made-up data*, unless the sentence says *quoted* (from `SPEC.md` or `REVIEW_spec.md`) or *estimated*. The measured ones say nothing about a real model. **No beta, slope, error, share or verdict of the real records was computed or seen.** Of the real files I looked only at hashes, field names, types and counts (section 6).

| Program | sha256 after the repairs |
|---|---|
| A: `research_autonomy/code/x12/stage_a_a.py` | 1f2f867bcbe04a3f812d1de8f34b50b254b21675c1cf3ec544864ab392955491 |
| B: `research_autonomy/code/x12/stage_a_b.py` | 5e30e9fa0fe78f4e275c24cbb4c435b7b9471dbf8273c8f1875040bd0155f796 |

Python 3.14.8, numpy 2.5.1, scipy 1.18.1, CPU.

## 1. In short

- **Ready for the one real run**, once both programs are committed. Both refuse the real files before that.
- All tests of 2.8 and 3.4 pass in both programs.
- The two programs disagreed at first, also in verdicts. 22 points were decided from the text of `SPEC.md`: 18 differences and 4 flaws that both had (section 3). Now they agree on 18 made-up sets in every shared number, verdict and sentence when they use the same scene draws.
- Six planted faults (and three more) were all noticed. Three of the six slip past A's own tests, and one of these, a wrong DIODE focal, slips past B's too: only the comparison sees it. **So the comparison after the real run is needed, not a formality.**
- **The owner's marks stop a right fix almost always**: in 100.0% and 98.5% of the sets at response 0.82, in 90.5% and 90.0% at response 0.70 (programs A and B). The reason is not only chance, see 2.2.

## 2. The tests SPEC.md asks for

### 2.1 Section 2.8 (E12)

| Test | Asked | Program A | Program B |
|---|---|---|---|
| (i) y~ = x gives back K | 1e-9 | 6.9e-17, 3,545 of 3,820 images with own slopes | passes at 1e-9, 178 of 191 images with own slopes |
| (ii) known beta, no noise | A(1) finds it | exact in 5 of 5 held-out families; Fix B finds its line to 1.1e-15 | exact; Fix B finds the line back to the true focal |
| (ii) known beta, noise of (v) | about right | mean of 100 sets off by 0.0011 | 0.6980 +- 0.0008 for 0.7 in 40 sets. That is 2.6 standard errors low; 2,960 further sets gave 0.6998 +- 0.0001, so it was chance |
| (iii) false "above 0 in some family at 99%", 2,000 sets | at most 5% | 2.70% | 2.85% |
| (iii) 95% interval of the five-family mean covers 0 | about 95% | 95.2% | 95.5% |
| (iv) identities of 2.7 | 1e-9 | 4.3e-15 | passes at 1e-9 |

(iii) tests normal data only. *Quoted from the review, not measured here:* with strongly skewed scene values the 95% interval of the five-family mean covered 91.6%.

### 2.2 Section 2.8 (v): how often the owner's marks stop a right fix

200 sets per world and program, 300 draws per interval, marks as in the real run.

| World | Program | Zoom error under U | All five fixes trip | All five TRIPPED, SHOWN (a right fix wrongly closed) | The same without the 5% of rule 9 |
|---|---|---:|---:|---:|---:|
| response 0.82 | A | 0.086 | **200 of 200 (100.0%)** | 7 (3.5%) | 11 |
| response 0.82 | B | not printed | **197 of 200 (98.5%)** | 4 (2.0%) | 5 |
| response 0.70 | A | 0.118 | **181 of 200 (90.5%)** | 1 (0.5%) | 1 |
| response 0.70 | B | not printed | **180 of 200 (90.0%)** | 0 | 1 |

*Quoted:* `SPEC.md` section 5 expected about 99% and 90%. The fixed sentence of 2.6 has room for one pair of shares; both programs print A's (100.0% and 90.5%), and B's own pair stands in its table. The marks of both programs were also run on the same sets (A's sets 0 to 99 and B's sets 0 to 59, both worlds): the same fixes trip in 320 of 320 cases.

**Why a right fix trips.** Split of A's 400 sets (DIODE at 1321 only):

| World | Fix | Trips by harm | Trips by Z below 0.02 | Mean Z | Mean H over the families |
|---|---|---:|---:|---:|---:|
| 0.82 | A(0.5) | 187 of 200 | 194 | 0.014 | -6.8% |
| 0.82 | A(1) | 200 | 128 | 0.017 | -3.5% |
| 0.82 | B | 196 | 141 | 0.017 | -5.6% |
| 0.70 | A(0.5) | 195 | 0 | 0.035 | -14.7% |
| 0.70 | A(1) | 200 | 1 | 0.047 | -9.9% |
| 0.70 | B | 198 | 0 | 0.046 | -13.1% |

1. At response 0.82 even the true focal takes only 0.024 off the zoom error (0.086 to 0.062). The mark asks for 0.020 of this 0.024.
2. The harm is **not only chance**. NYU's and KITTI's true focals lie close to the typical guess of these made-up models. Stretching the guess gains nothing there and stretches its noise. A(1) makes NYU more than 1% worse in 92% and 97% of the sets (mean +4.0% and +8.2%) and KITTI in 62% and 72%, while the mean over the five families improves.

So a trip through NYU or KITTI is what a right fix looks like in this kind of world, and it can even be SHOWN. This depends on the noise `SPEC.md` chose for the made-up data. No mark changes because of it.

### 2.3 N3 on made-up perfect shrinkage (A, 100 sets, DIODE at 1321 is the truth)

UNCLEAR, hangs on the DIODE focal: 96. NO DISAGREEMENT SHOWN: 3. DISAGREE: 1. The run with 1321 says DISAGREE in 2, the one with 886.81 in 97, the one without DIODE in 95 (*quoted:* 97 to 100% and 99%). Half width of the interval of T: 0.10 (*quoted:* about 0.08). **UNCLEAR is therefore the expected answer even if the shrinkage story is exactly true.** The means of 400 noisy sets give back weight 0.80, tau 0.401 (0.4 put in) and mu 0.298 (0.3 put in).

### 2.4 Section 3.4 (E76)

Pure offset: P = P* = 0 to 5.6e-17 (A and B). Pure per-image gain with symmetric errors: O/G = -0.043, the exact value is -1/23. G = O + P to 1.4e-17 (A), passes at 1e-12 (B).

Verdicts in 100 made-up sets per world and program, 24 scenes, 300 draws, with rule 9:

| World | Program | NO GAIN SHOWN | ONE OFFSET | BOTH | PER IMAGE | UNCLEAR |
|---|---|---:|---:|---:|---:|---:|
| (a) every error halved | A | 0 | **0** | 24 | 1 | 75 |
| (a) | B | 0 | **0** | 21 | 0 | 79 |
| (b) one constant plus noise | A | 2 | 97 | 0 | 0 | 1 |
| (b) | B | 3 | 95 | 0 | 0 | 2 |
| (c) 10 of 24 errors halved, plus noise | A | 26 | 24 | 0 | 0 | 50 |
| (c) | B | 33 | 30 | 0 | 0 | 37 |

ONE OFFSET in (a) may come in at most 5%: it came in 0 of 200. A real per-image gain ends as UNCLEAR in about three of four cases. In (c) a gain in a few photos is called ONE OFFSET in about one of four. The gap between A and B in (c) comes from the random sets: on the same sets both give nearly the same shares (UNCLEAR on A's sets: 50 in A, 46 in B; on B's sets: 36 and 37). With only 300 own draws each, their verdicts were the same in 92 to 100 of 100 sets.

## 3. The two programs against each other

### 3.1 Before the repairs

- On set a1 (10,000 own draws each) all 1,964 shared points were equal to 1.5e-14 and the interval ends within 1.94% of the width. **But 30 of 203 verdicts, reasons and sentences differed.** Most were wording, some were real: Fix B for ViT-L was NOT SHOWN in A and SHOWN in B.
- Over 9 sets with the same draws, 22 to 36 of 203 differed per set. On one set E76 said NO GAIN SHOWN in A and UNCLEAR in B.
- **Both programs crashed** on sets c0, c1 and c3 (division by zero in the angle of mu), because beta3 is 1 up to rounding there.

| # | What differed or was wrong | SPEC.md | Wrong | Repair |
|---|---|---|---|---|
| 1 | A verdict must survive moving an interval end by 5% of the width | 1, rule 9 | B | B moves each end outwards by 5% before it judges; the verdict before that is printed as "as computed" |
| 2 | E76 variants used different scene draws | 1, rule 5 | A | one set of draws for all variants with the same scenes |
| 3 | Reasons of Fix B did not all name their DIODE focal | 2.6 | B | every reason has its focal |
| 4 | Sentence "for <names> ... (say which)" did not group by reason | 2.6 | A | grouped |
| 5 | Each program quoted its own pair of shares | 2.6, 2.8 (v) | neither, the text allows both | both quote A's pair |
| 6 | Wording of the passing sentence, the control, and "pass within the error of the straight line" | 2.6 | both in parts | wording of `SPEC.md` |
| 7 | Harm seen only on DIODE, and the A(0.25) sentence | 2.6 | both in parts | one common sentence each |
| 8 | Names of the three outcomes | 2.6, table | both in parts | names of the table |
| 9 | N3: sentence per run, "closes" per model, what holds if a focal is settled | 2.7 | both in parts | as in `SPEC.md` |
| 10 | Separate intervals for beta1, beta2, beta3 | 2.7, "never three separate intervals" | A | intervals for T and B only |
| 11 | E76: number format, and the second ending when P* lies wholly below 0 | 3.3 | both in parts | as in `SPEC.md` |
| 12 | TUM and DSEC (3 scenes) had no interval | 1, rule 6 | B | intervals where every draw is defined; none for O, P, O - P and P* |
| 13 | Beta at 1.5x was not taken from the stored ratios | 2.3 | B | stored fields |
| 14 | A failed photo left only its own model in A, all four in B | 2.1 does not say | neither | B's reading: it leaves all four, because all models are compared on the same photos; it is named |
| 15 | The kind of mean was not named | 1, rule 4 | A | "arithmetic" |
| 16 | The crash above | 2.7 | both | repaired |
| 17 | With beta3 within 1e-6 of 0 or 1, tau and mu were rounding noise | 2.7 | both | not "between 0 and 1": no prior is given |
| 18 | "Within chance" was said where D is beyond chance but the usable AbsRel estimate is not worse | 2.6 has no word for this | both | "is not confirmed by the AbsRel estimate"; the mark stays TRIPPED, NOT SHOWN |
| 19 | A `delta_med` that is not a number was not a failure | 2.1 | A | failure |
| 20 | Tables: U and K rows in one table, input size and percentiles missing | 1, rules 1, 2, 5 | A | separate tables, both printed |
| 21 | a0 and a1 were not printed | 3.2 | both | printed under "diagnosis with true depth" |
| 22 | The printed text did not say whether the input is real | 1 | B | said in the first line |

B's output file now uses A's names for the numbers. B also has a new command `compare` for rule 9.

### 3.2 After the repairs

- **Same scene draws in both, 18 sets** (4 from A's generator, 5 from B's, 8 from mine, 1 set of made-up rooms): no difference in about 6,040 common numbers per set (largest 7e-10) and in 182 to 190 verdicts and sentences per set. The worlds include a right fix, no zoom error, noise only, a pure offset, a pure per-image gain, over-response, nearly equal focals, ties, and a wrong focal that hides a size error.
- **Own draws, 10,000 each, 11 sets**, as in the real run:

| Sets | Largest gap of a point | Largest shift of an interval end | Verdicts and sentences that differ |
|---|---:|---:|---|
| a0, a1, b0, b1, b3, c4, c5, rooms | 4e-10 | 1.99% of the width | 0 (on c4 one verdict before rule 9, which decides nothing) |
| b4 | 2e-14 | 1.58% | **1**: whether DIODE indoor belongs to the list of harmed families of FoundationGeo's A(1). The moved end lies at -0.00005 in A and +0.0014 in B. Rule 9: the weaker one |
| c0, c7 | 7e-8; 1e-11 of the value (numbers up to 1e132) | **above 5%** | 0 |

- **c0 and c7 miss the 5% of rule 9**, only for Fixes A of the one model in each set whose guess ignores the zoom (beta 0.02 and -0.01). There 1/beta has no stable value and the widths run into the thousands. *Quoted, section 5:* the real guesses follow 0.72 to 0.89 of a zoom, so I do not expect this in the real run (*estimated*).
- **Random numbers** fed into the marks, 1,500 rounds with 60,000 marks: every outcome, reason and sentence was met, no difference.
- Verdicts that hang on rule 9 occur in these sets: 11 of 360 marks, 1 of 72 for N3, 1 of 18 for E76, the same ones in both programs.

## 4. The same mistake in both?

- **Signs**, derived again from the source of E020, the adapters and the solver: e > 0 is too far; a larger focal gives a larger shift and a larger depth; the zoom error is crop minus whole photo, so the move of the whole photo enters it with a minus sign. Both programs agree with this. Held out: both DIODE families leave together. Unit: whole scenes are redrawn, with all their images.
- **Third version.** I wrote sections 2.2 to 2.7 and 3.2 once more in plain loops, with scenes really copied in every draw and my own reading of the marks. Seven models from seven sets, 60 draws: 929 to 942 numbers shared with each program, 458 or 464 of them interval ends. All are equal within 6e-13, and so are all 8 verdicts per model.
- **Made-up rooms** with a real shift solver (191 rooms): with the true focal above the guess, the known-camera solve is farther in 100% of the rooms. The slope of ln depth on ln focal has median 0.81 (5 to 95%: 0.31 to 0.95).
- **The calculation against a really solved fix**, the same rooms. Fall of the zoom error, solved / calculated: A(0.5) 0.0348 / 0.0359, A(1) 0.0485 / 0.0486, B 0.0488 / 0.0494. **Harm H is less exact: off by up to 4.0 points in a family for a fix (A(1), DIODE outdoor: -17.4 / -21.4) and 9.4 points for the control.** The "3 points" of 2.6 can therefore be too small. No mark changes; the results should say it.
- **By hand:** ln(1321.38 / 886.81) = 0.39880; 1321.38 px at 1024 x 768 is F = 2.0647; perfect shrinkage with weight 0.8 gives beta1 = beta2 = beta3 = 0.8 and T = B = 0; the zoom response with growing noise is 1.072 (*quoted:* 1.07).

Flaws common to both were found (numbers 16, 17, 18 and 21 above) and repaired. As far as these checks reach, none is left. No sign or formula was wrong in either program.

## 5. Planted faults

One at a time, in a copy of A and in a copy of B, then compared with the untouched other program: sets a1 and b3, 1,000 own draws. Without a fault this comparison shows 0 points and 0 words, and 2 and 14 interval ends above 5% (1,000 draws are few).

| Planted fault | A's own tests | B's own tests | Comparison |
|---|---|---|---|
| Sign of the whole photo's part in the zoom formula | noticed, (i) | noticed, (i) and loops | 192 points, up to 62 words |
| Wrong family left out: the other DIODE family stays in the training | **missed** | noticed, loops | 488 and 513 points |
| Scenes not redrawn | noticed, (iii) | noticed, 2 tests | all 1,700 interval ends |
| Percent of the new error in place of the old one | **missed** | noticed, loops | 159 points, but no verdict |
| Wrong second DIODE focal, 927.06 (fy) for 886.81 (fx) | **missed** | **missed** | 201 to 209 points |
| Zoom mark 0.03 for 0.02 | noticed, marks | noticed, marks | 2 and 9 words, no number |
| Extra: DIODE slopes with the 886.81 focal | noticed, (i) | noticed, loops | 744 and 771 points |
| Extra: E76, own scene not left out of the offset | **missed** | noticed, 3 tests | 37 and 40 points |
| Extra: rule 9 forgotten (A: in N3 only) | **missed** | noticed, stored counts of 3.4 | A: only on set c2, where the N3 verdict hangs on it (4 words), not on 4 other sets. B: 7 words on a1, 0 on b3 |

A wrong constant shared by both programs would be seen by no test and by no comparison. That is why the constants were checked by hand.

## 6. The path of the real files

- All six sha256 are those of `SPEC.md`. Every photo has every field the programs read, with the right type; nothing is null or not finite. (The blur control is absent for the 111 photos whose crops needed no enlarging; neither program reads it.) 191 photos per model, the same in all four; photos and scenes per family as in 2.1; no reserved scene. In the S12 file, regime K is picked by its exact name, so `K_metric` is not mixed in.
- Rehearsal: made-up files were entered as "the frozen ones" in memory. Both programs refused while they were not committed, then went through the whole path of real input (strict checks, tests first, output). The commit check says yes for `SPEC.md` and no for the two programs, as it should today.
- Both programs store the same `code_identity()` digest.

## 7. What failed or is weak

1. The crash and the 22 differences of 3.1.
2. After repair 1 the stored counts of B's tests (v) and 3.4 no longer fitted and were measured again. Without rule 9 they are exactly the old ones.
3. Interval ends off by more than 5% in c0 and c7, one list off in b4 (3.2).
4. Five of the nine planted faults slip past A's own tests, one past B's (section 5).
5. H can be off by more than 3 points (section 4).
6. My third version overflows for the model of c7 whose guess ignores the zoom. That is a limit of my tool; the two programs agree there.
7. Printed by one program only, so not checked twice: intervals of the AbsRel estimate, shares outside the stretch, raw AbsRel of E76 and the split of stand-ins by reason (A); constants of the fitted lines, 99% intervals of beta at 1.5x and combinations of role, tokens and regime beyond 3.1 (B). None of them decides anything.
8. Four commands took 2 to 6 minutes, over the limit of one minute, because the Mac was overloaded. Twice my next command overlapped with the slow one.
9. B's test (ii) with noise lay 2.6 standard errors low; more sets showed chance (2.1).

## 8. Readings and guesses

- **For the lead to confirm: difference 18 is the one place where the wording goes beyond `SPEC.md`.** It came up in none of the 360 fixes of the 18 sets. If the literal text is wanted, the phrase becomes "is within chance" in both programs.
- Rule 9 is read literally: a verdict that a 5% shift of an end could flip gives way to the weaker one, in each program by itself. After the real run a flip between the programs is still possible at the border; then the weaker one counts.
- P* exactly on the border counts as not shown, so ONE OFFSET rather than BOTH.
- A photo that fails in one model leaves all four (number 14). None fails today: *quoted* from 2.1, and `delta_med` is there in every row (looked up by name only).
- The limits 1e-6 for "between 0 and 1" and 1e-12 for rounding are mine.
- `SPEC.md` rule 10 names `e12.py`, `e76.py`, `e12.json`, `e76.json`; the programs and outputs are called `stage_a_a` and `stage_a_b`, both tests in one file.
- Not checked: FoundationGeo's own solver (its source is not on this disk), and which DIODE focal is right (E28).

## 9. Commands

From the repository root, after both programs are committed without changes. Each takes about 15 to 40 seconds and never overwrites.

```
source .venv/bin/activate
python research_autonomy/code/x12/stage_a_a.py run research_reset/experiments/E020_camera_consistency research_reset/architecture_v1/s12/results/per_image.csv research_autonomy/experiments/X12_reasoned_ideas/stage_a_a.json
python research_autonomy/code/x12/stage_a_b.py run research_reset/experiments/E020_camera_consistency research_reset/architecture_v1/s12/results/per_image.csv research_autonomy/experiments/X12_reasoned_ideas/stage_a_b.json
python research_autonomy/code/x12/stage_a_b.py compare research_autonomy/experiments/X12_reasoned_ideas/stage_a_a.json research_autonomy/experiments/X12_reasoned_ideas/stage_a_b.json
```

The tests again: `stage_a_a.py selftest`, `stage_a_a.py selftest v 0.82` and `v 0.70`, `stage_a_a.py selftest n3 0 100`, `stage_a_b.py selftest`, `stage_a_b.py selftest v`.
