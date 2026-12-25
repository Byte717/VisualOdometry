# New ideas that survived (X12, Stage C), 2026-12-23

## The answer in five lines
1. Sixteen ideas were looked at. **None of them is likely to give a better depth model.** Nobody found a new, cheap source of true size in a single photo.
2. Two ideas are kept. Both are possible *findings* for a paper, not improvements.
3. **Idea 1:** being best on the usual seven test sets says little about who is best on the next one. Its next test needs no GPU and no data download.
4. **Idea 2:** the usual training error makes near objects slightly too wide in the depth map. Showing that needs a few GPU hours and your yes.
5. **Recommendation:** do the first step of idea 1 (count the usable test sets), and stop there if there are fewer than 15. Leave idea 2 until the main test and the multilevel test are done.

*How to read the numbers.* "Measured here" = from stored predictions on photos already used before: good for rejecting an idea, weak for supporting one. "Reported" = in a paper. "Guess" = a guess. Brackets are 95% ranges. "Size error" = |ln(predicted / true distance)|, raw metres.

---

## Kept 1. Who wins on the next test set?

**Claim.** Among today's strongest depth models, a lead of 10% or more on the usual test sets hardly tells which model wins on a further set.

**Reason, with a number.** MetricAnything has 19% less size error than MoGe-2 on average over seven sets (ln ratio -.21). But that ratio jumps from set to set by .39, almost twice the lead, and MoGe-2 wins on three of the seven sets. Medicine reports the range to expect in the *next* trial. Depth papers stop at the average.

**What I checked myself** (own code, 4,325 stored photos, measured here). Take the leader on six sets, then look at the seventh. 50% is a coin toss.

| Pairs of models | Camera not given | True camera given |
|---|---:|---:|
| Seven strong models, lead of 10% or more | **51%** [40, 67] | **60%** [46, 73] |
| The same, only where the seventh set is itself clear | 48% [37, 68] | 60% [38, 85] |
| The same with the older Depth Pro added | 66% [58, 76] | 70% [62, 80] |
| Control: large against smaller version of one model | **94%** [90, 98] | **91%** [80, 98] |

- The control is the important new part. The sets *can* rank models: they do it reliably inside one family. They fail between families.
- The failure is not just measuring noise: it stays when only clear results are counted.
- I confirm the proposer's 20 of 28 pairs "decided" on the seven sets and 0 of 28 for a new set. **But "0 of 28" should not be the headline.** With seven sets that range is so wide that it decides only 3 of 16 large-against-smaller pairs, which are almost certainly real.
- Proposer's check on three later sets, which I did not recount: the leader won 16 of 30, and 14 of 24 where it led by 10% or more.

**Weak points.** I left Depth Pro out after seeing the numbers. The model pairs overlap, so the seven sets are the real sample. Only size error was recounted, not AbsRel. Some models were trained on some of these sets.

**Nearest paper.** [2611.20518](https://arxiv.org/abs/2611.20518): averages hide failures and the top order cannot be resolved; nothing found there about a new set. [The Benchmark Lottery, 2107.07002](https://arxiv.org/abs/2107.07002): the choice of tasks can change who wins, in other fields. So the general point is known; the measurement on metric depth, with the control, was not found in my two searches or the proposer's four.

**Nearest idea thrown out here.** `contrarian-3` (scores rest on about seven cameras; inconclusive). That was about the camera. This effect stays when the true camera is given. The rejected idea "the average stands on 23 places" becomes one table in this one.

**Test that can kill it.** Published result tables, ratios only inside one table, raw metres only, camera given and not given kept apart, training sets marked, whole sets redrawn for the range.
- Not read if fewer than 15 independent sets outside the usual seven are found. Count these first.
- **KILL** if the leader by 10% or more wins the left-out set in **80% or more** of cases.
- Supported only if the upper end of the range is below 80% **and** the large-against-smaller control is at 85% or more in the same tables.

**Cost.** No GPU, no data download. The proposer estimated 6 to 8 hours of one agent; not checked.
**Odds (guesses).** Enough sets exist: 50%. It then holds: 70%. A paper on this alone: 7%. The main table of a measuring paper: 15%. A better model: under 1%.
**At best.** A checkable warning to the field, a rule for wording claims (compare a model with its own base, not with strangers), and a good reason for averaging models: the best one cannot be picked in advance.
**What you would have to allow.** Nothing for this test.

---

## Kept 2. The loss pays for fat rims

**Claim.** A training error divided by true depth (used by MoGe-2 and FoundationGeo) makes near things too wide at uncertain edges, more so for larger depth jumps; an error on log distance does not.

**Reason, with a number.** Person at 2 m, wall at 6 m. Drawing a wall pixel as person costs 4/6 = .67. Drawing a person pixel as wall costs 4/2 = 2. So "person" is the cheaper answer once its chance is above 1/4, not 1/2.

**What I checked myself**
- *The formula.* A brute-force search for the cheapest map gives the same shift as the formula, and no shift for a log error.
- *The papers.* MoGe-2 and FoundationGeo divide by true depth; UniK3D uses a plain error on log distance (read through a fetch tool). FoundationGeo starts from a different encoder than MoGe-2 by its paper, so its rim is probably not inherited from MoGe-2's weights.
- *The size of the effect* (stored output, 692 computer-made photos with exact truth, 384 px maps):

| Depth jump (middle value) | FoundationGeo minus UniK3D, measured | Predicted by the formula |
|---|---:|---:|
| 1.54 | .127 px | .133 px |
| 2.36 | .245 px | .267 px |
| 4.57 | .498 px | .440 px |

The prediction uses UniK3D's own edge spread minus rounding (about .49 px) and nothing fitted. I thought of this comparison after seeing the data, and with another way of placing the edge the match is looser (75 to 99% of the prediction).

**Against it**
- **MetricAnything leans just as much (+.253 px), although its paper gives a *log* error for its student.** It started from MoGe-2, so the lean may be inherited. If not, the claim is wrong. The paper does not say which error this version used.
- Loss and model family are still mixed: UniK3D and UniDepthV2 come from the same group.
- On real photos it is thin: MoGe-2 minus UniK3D +.074 [.005, .138], FoundationGeo minus UniK3D +.054 [-.048, .153]. MoGe-2 on ETH3D and NYU shows the opposite sign.

**Nearest paper.** [TWISE, 2104.02253](https://arxiv.org/abs/2104.02253) uses a lopsided error on purpose, so the mathematics is known. [MonoManiac, 2612.11021](https://arxiv.org/html/2612.11021) calls AbsRel unreliable at edges because it favours blended pixels, and names no near or far direction (first half read). New would be: the *standard* error has this lean, measured, with its cause shown.

**Nearest idea thrown out here.** E001 to E034 (moving edges) and E37/E38 (edge decoder, clean-up). They tried to sharpen or move edges. None named a cause, a direction or a formula.

**Test that can kill it.** One starting network, three short trainings that differ only in the weight, changed both in the error and in the alignment step before it:
- **A:** 1 / true depth of each pixel (as now). **B:** 1 / average true depth of a small window, the same on both sides of an edge. **C:** 1 / true depth squared, which should lean *more*.
- **KILL** if B leans less than **.10 map px** below A at jumps above 2, while C leans clearly more than A.
- If C does not lean more, or the lean is still moving between two training lengths, the training was too short: "not read", not "no".
- Cheaper stop before that: MoGe-2 on the same 692 photos. Killed if MoGe-2 minus UniK3D has its upper end below +.10 px at jumps above 2. It cannot prove the cause.

**Cost (estimates).** Cheap stop: .2 GPU hours. Three trainings: about 3 to 5 GPU hours, plus code and review.
**Odds (guesses).** Loss confirmed as the cause: 45%. A short paper: 8 to 10%. Better average depth: 0%; AbsRel should get slightly *worse*.
**At best.** A one-line change removes a rim that people see and that spoils widths for robots, and explains why chasing AbsRel keeps it.
**What you would have to allow.** Both steps: they run and train a model.

---

## Rejected, one reason each

| Idea | Why not |
|---|---|
| Office ceilings as a ruler for far rooms | **Closest to being kept.** The geometry works, but it is a test set, not a better model; the first step may be unreadable (3 of 55 photos means 7 to 99 of 654), and the finding needs a download, a model run and marking 100 buildings. Take it up only if you want a far-room test for its own sake, and count photos first |
| The edge score measures sub-pixel shift | Depth Pro's own appendix already tests its score on shifted truth (found by a reviewer); no sign that model rankings change |
| Wires against the sky are deleted by a cut | One threshold in one code base; not measured, and no test set would show it |
| The allowed change under a crop | The test cannot fail properly: pure random jumping would also count as "necessary change". See hole 1 |
| Check stereo-video metres with people | At best about 2% gain, too small to be shown; misses a real fault half the time. Keep the warning: do not use this set as the reference in K15 |
| Tagged metres | 3.1 GPU hours for a number about a training route that already failed its gate; .20 and .50 are hardly told apart |
| Disagreement ranks data sets, not photos | Known for classifiers; its exact form already missed by about 1.9 times on the two sets added later |
| Shift the patch grid | Published (2606.08132); the middle value of four passes can still place points in mid-air |
| When asking the same model again is pointless | A textbook identity; testing it only tests arithmetic. Good for one sentence |
| Painted surroundings repair an offset | Six points looked at afterwards; other models keep their gain without those sets |
| A yardstick that never sees the photo | The fixed distance is taken from the set's own truth, so losing to it does not show that a model cannot read size. Keep it as a table column |
| AbsRel leans towards too near | Old law; the lean is worth about 2%, less than what separates good models. Always print log error beside AbsRel |
| The seven-set average stands on 23 places | Half published, and redrawing scenes is already our rule (E59). Merged into idea 1 |
| Sharper is not truer (ring correlation) | The effect may come from how the stored maps were shrunk; two of its three parts died in the proposer's own test |

The camera angle returned no idea: four leads were tested on stored records and all four died (`ideas_raw_optics.md`).

---

## Holes in the owner's ideas file

Found by the agent in `ideas_raw_attack.md`, which read excerpts, not the whole file. I checked the reasoning of 1, 2, 3 and 5; the other numbers are quoted from stored results.

1. **"A zoom should not move the prediction" is too strict.** A crop shows less, so even a perfect estimator changes its answer, and a model that always says "3 m" gets a perfect zoom score. *Correction to the agent:* its sums do not show that today's changes are justified, because random jumping gives the same result. **For test E12:** print the size error on the crop itself beside the zoom error. Otherwise a fix can win by ignoring the picture.
2. **"The scale number is often wrong" blames the smaller part.** For MoGe-2 the lens part of the size error is .112 and the scale part .095. In squares, 58% comes from the lens.
3. **"65% of the error is one number" is not a share of a whole.** Perfect shape with the wrong scale would still leave almost all of the error. The parts do not add up to 100%.
4. **"The photo holds no more size information" is contradicted.** Averaging five unlike models on the same photo cuts the size error from .146 to .097.
5. **"P(K) below .5 means stop" contradicts the file's own formula.** At .4 the formula still gives 2 to 4%, about what the file expects from E53.
6. **Edge ideas were dropped with a score that cannot see edges.** E37 and E38 fell largely because raw AbsRel did not move. For the edge goal that is no reason.
7. **"Gated per family" cannot be used on one photo.** The photo does not say which family it is from, and the gate was found by looking at the truth.
8. **"The shape is nearly right" fails for cues that need small depth differences.** Lens blur gives the scale with a spread of .088 on laser shape and .252 on predicted shape (K7).
9. **The main example of range compression is probably a unit fault** (likely, not proven; `LITERATURE.md`, E29). A slope below 1 of prediction on truth proves nothing either: good estimators show it too.
10. **The panel's votes carry little evidence.** With three voters, 3-0 and 2-1 are the only majorities. By the agent's count only 11 of the 66 one-line reasons cite a measured number.

---

## To disclose
- The edges agent's first ETH3D sums included 9 photos from the locked scenes delivery_area, pipes and terrace. Only pooled averages were seen. It blocked the scenes and recounted; the ETH3D sign quoted above is from the recount.
- Text searches by two agents returned a few lines from `experiments/X6_claim1`. By their reports nothing was changed or used.
- My own checks are one agent's work. **Before any number here decides something, a second agent must recount it.** Scripts and output: `ideas_check/` (my recount and copies of the proposer's scripts) and `edges_check/`.
- No model was run, nothing was downloaded, nothing was committed.

---

## Correction (2026-12-23, after `FULL_FILE_CHECK.md`)
Added at the end; nothing above was changed. The holes were written from excerpts; the whole file has now been read. "l." = line of that file. Both kept ideas are new against it and not killed by it.
1. **Two sentences in quotation marks are not in the file.** Hole 1: it says "the ideal is 0" (l.63) and itself grants a part that no focal fix removes (l.255 to 262). New is only that a constant answer gets a perfect zoom score. Hole 4: it says "no new information about scale", not "cannot reduce error" (l.1855), and caps averaging at -5 to -11% raw AbsRel (l.1886). Our .146 to .097 (size error, raw, camera unknown, other photos) only questions that cap. Hole 5 is a paraphrase, not a quote.
2. **Hole 3** is already admitted in the file (l.1132). **Hole 9:** the file had withdrawn general range compression itself (l.1435 to 1439). **Hole 2:** on its own 200 photos the file gives the lens 42% of the squared error (l.1127); our 58% is from 4,325 other photos.
3. **Hole 6 is half right.** E37 also fell on two edge results (l.2382, 2383). The point stands for E38.
4. **Hole 10:** "cite a measured number" should read "carry the label MEASURED".
5. **Kept 2:** "none named a cause, a direction or a formula" is true for edges only. For the size of a whole photo the same mathematics is in the file (l.469, 1486). Its test must keep MoGe's existing edge loss (l.2375) equal in all runs, and short retraining alone already cost .07 to .22 in edge F1 on Booster (l.474, 475).
6. **Kept 1, second count by the lead (D111):** the leader wins the left-out set in 43% (camera unknown) and 58% (known); large against small versions 92% and 89%. Same conclusion as the table above.
7. **The recommendation in line 5 is replaced by `SUMMARY.md`:** the count of test sets is parked. By the guesses above it ends in a finding in about 1 of 3 cases (.50 x .70), and it cannot improve a model.
