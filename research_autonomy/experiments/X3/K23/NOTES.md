# K23, parts A to D: choices written before scoring
State 2026-12-23, 13:20 EST (**later steps: see the last section, "Stage 3"**). Not scored. The full predictions are not made yet: the cluster login closed at 12:12 EST, before the two jobs were submitted. Script `code/x3_autopsy.py`. Rules and marks: `AMENDMENT_1.md`, unchanged. No part's number has been computed on real photos.

## Words
- e = ln(predicted depth / truth), median per photo. S = the number that turns the relative map into metres.
- New error of a run = stored e + ln S of the run - ln S of frozen MoGe-2, both at 1,200 tokens on the stored training view.
- Macro = photos equal within a site, sites equal within a family, families equal.
- Interval = 95%, 10,000 redraws of the sites within each family, seed 0.

## Fixed by the amendment and checked by the script
- Runs b0, b1, b2, `last.pt`, step 1,700. The three configurations differ only in the seed.
- Photo lists: fingerprints, photo and site counts equal the judge's (2,221; 673 in 147 sites; 402 in 93 sites). No leaked photo of `leaks.json` is left in the clean list. Copy: `k23_photos.json` here.
- 13,309 training photos (full views, five families) and all 1,129 stop photos (seven families).
- **No gate site.** The site split needs the index lines of all sites, as in `train_c1.py`. Gate lines are dropped at once, and an assertion refuses any gate site among the photos used. No gate picture is opened.

## Open points and the reading chosen
| Part | Open in the text | Choice |
|---|---|---|
| A | How R is built | Per family: (C1 / MoGe-2 on training photos) / (C1 / MoGe-2 on stop photos), each a site mean of the absolute error. C1 = mean over runs of the absolute error. R = geometric mean of the five values |
| A | Interval | Training and stop sites are redrawn separately. Printed only, no condition |
| B | "Gain" | 1 - macro abs(mean of the three errors) / macro mean of the three abs(errors). Interval printed only |
| C | "The ensemble" | Mean of the four members' errors, as in `c1_score.py`. Members get the training crop at source size and no camera data (setting U) |
| C | "Three-run mean error" | The signed mean of the three errors, because the new error is half of it plus half of the ensemble's error |
| C | "Family mean error, from the other sites" | Mean of the signed site means over the family's other sites among the 402 photos. Computed once, not again in each redraw |
| C | "Half of B's gain here" | B's formula on the same 402 photos. Each single run also loses its own family mean from the other sites |
| C | Interval | For the whole statistic: gain minus half of B's gain |
| D | Baseline | ln S of the run, slope and constant refitted by least squares on the 13,309 photos |
| D | "Remaining error" | The error left **after** that refit. So "no correction" equals the baseline exactly, and the refit itself cannot count as a gain |
| D | Weights | All training photos equal ("the penalty is per photo"): mean squared error + penalty x sum of squared weights |
| D | Tokens | Class token and mean patch token after the encoder's last norm, 2,048 numbers, each run its own. Standardised on the photos used for the fit |
| D | Penalty | Per run. Five folds of places, by hash within each family. Refit, standardising and ridge are repeated in each fold. Lowest macro absolute error on the left-out places wins; a tie goes to "no correction" |
| D | Score | Absolute error averaged over runs, on the 673 stop photos |

**Report only, decides nothing:** the values per family, C's two gains one by one, D's slopes and penalties.

## Self test (made-up data, real number of stop sites)
| Part | Must pass | Must not pass |
|---|---|---|
| A | true R .60: 20 of 20 at or below .80 | true R 1: 0 of 20 |
| B | run noise as large as the shared error: 20 of 20 | run noise a fifth of it: 0 of 20 |
| C | a quarter of the ensemble's variance shared with C1: 19 of 20 | same floor for both, run noise .6 of it, ensemble with a constant offset: 0 of 20 |
| D | a second direction in the tokens carries size: 10 of 10 | only slope and constant of C1 are wrong: 0 of 10 |

A made-up gate site is refused. The cases are easy ones; the judge's power figures stay the ones to quote.

## Pilot (24 photos for C, 24 per family and role for the predictions)
- **Crops:** frozen MoGe-2 on the cut source photos repeats the stored errors exactly (largest difference below .00001), and the number of known pixels is the same.
- Match between the crop and the stored training view: r at least .996 (24 photos).
- **Changed after the pilot, before any score (`RULING_2.md`):** a match of .99 or less no longer stops `crops`. It is only printed. The limit was my own addition and can stop on a correct cut; the exact checks stay (field of view and size in `crops`, MoGe-2's stored error within .01 on every photo in `moge`).
- The class token fed through the frozen scale head gives the run's own ln S (asserted for every batch, .001).
- sha256 of `last.pt`: b1 8fbae3b4e30092b9 and b2 f906f2d669c4f7bd, the same on ilab1 and in shared storage. The shared copy of b0 is e54005b61636748f; its value on ilab1 is in the pilot log (`slurm/x3_k23_2101028.log`) and still has to be compared.
- The four members ran on all 24 photos without a crash. Their shape errors and coverage have not been looked at yet.
- Speed: 41 photos/s with start-up, 3.8 GB. The four members need 4 to 13 s for 24 photos, start-up included.
- **One bug found and fixed:** a wrong check of the token count stopped the first pilot. It did not touch any number. The self test ran before this fix and was not repeated; only that one assertion changed.

## Known before scoring
`log.jsonl` and `WINNER.md` give the mean absolute error on **all** stop sites, leaks included, for each run and family. `check` compares the saved predictions with these logged values and prints only the largest difference.

## Limits
- A cannot separate "too few places" from "the same photos too often".
- D's training errors are small because C1 has trained on these places. This can hide a missing signal, so a miss says "not shown".
- A miss in C says nothing.
- All photos passed the MoGe-2 filter (abs(e) below 1).

## Still to do before the review
Script md5 9cda56749562cf12fcd4296d008f5aac, on the Mac only. `code/ra` still holds the version before `RULING_2.md` (cf9377500df62dcbdbec6a8e2a8011ed): **copy `code/x3_autopsy.py` and `code/x3_k23_run.sh` there first.** The run file holds the same commands as the pilot that ran, but has not been run itself. The self test should be repeated on the final file.
On ilab1, in `code/ra` (two GPU jobs, about 25 minutes by the pilot's speed):
1. `sbatch --parsable -w ilab1 --mem=40G -t 01:30:00 -J x3_k23 gpu.sbatch bash x3_k23_run.sh preds`
2. `sbatch --parsable -w ilab1 --mem=40G -t 01:00:00 -J x3_k23 gpu.sbatch bash x3_k23_run.sh c`
3. Then, on the CPU: `python x3_autopsy.py check $VO/results/x3/K23`. It must end with `ok`.

## To score, once, after the review
`python x3_autopsy.py score $VO/results/x3/K23 $VO/results/x3/K23/score.json reviewed`. It repeats `check` first and stops if `score.json` exists.

## Stage 3, written 2026-12-23 14:18 EST, before any score
The login is open again since 13:50. Reviewer's points and what was done:

1. **Predictions missing: being made.** `x3_autopsy.py` on the cluster is the reviewed and committed file (md5 9cda5674...); `x3_k23_run.sh` was copied (dd8e6dbf...). `train_c1.py`, `train_scale.py`, `models.py` and `predict.py` are the same on Mac and cluster. Jobs 2101697 (`preds`) and 2101699 (`c`) were submitted at 14:17. The self test runs again on the final file.
2. **Part D can pass while its ridge is worse than C1 itself: confirmed** from the reviewer's log (made-up data without a signal; a mean offset of .10 in MetricScenes' training errors gives 42 false passes in 60, 41 of them worse than raw C1). The reviewer proposes an extra condition. **I do not add it: the marks are fixed and there is no ruling by the lead.** No code changes. Fixed now, before the score:
   - D's verdict follows the mark as written (gain of 5% or more, interval above 0).
   - Next to it stand the ridge's and raw C1's macro errors on the same 673 photos, both from `score.json` (mean over families of `D.family.*.ridge` and `B.family.*.single`).
   - If D passes but the ridge is not at least 5% below raw C1, the result says "pass by the mark, but the reading 'the readout holds it back' is not supported", and the lead decides about X3.3. If D misses, the point changes nothing.

Smaller points of the review:
- `score` is called once, with exactly the path given above.
- A: `X3_ideas.md` opens K24 for "unclear" (.80 < R < .90) too.
- If D passes, the values per family say whether the gain comes mainly from Hypersim, whose stop rooms share scene volumes with training rooms.
- The members' lowest coverage on the 402 photos is printed before the score. It decides nothing.
- b0's `last.pt` on ilab1 is e54005b61636748f, the same as the shared copy. Closed.
- If `check` misses one of its limits, the limit is not loosened: the part is "not read" until a written ruling.
- **Ruling 2 was needed:** all 402 crops are cut; the lowest match is r = .9886 and one photo lies below .99.

**State at 14:37 EST, still before any score.** Everything the score needs exists and passes.
- Both jobs ended with exit code 0. Final checksums of `last.pt` on ilab1: b0 e54005b61636748f, b1 8fbae3b4e30092b9, b2 f906f2d669c4f7bd.
- Self test on the final file: the same counts as in the table above, `ok`.
- Frozen MoGe-2 repeats the stored error on all 402 crops (largest difference prints as .00000).
- Lowest coverage of each of the four members: 1.0000. No failures.
- `check` ends with `ok`: list fingerprints match; frozen ln S differs by at most .00195 (limit .02); the logged stop errors of b0, b1, b2 are repeated within .00028 (limit .002).
- Now `score` is called once. **Done 14:38 EST, exit code 0: see `RESULT.md`.**
