# New ideas, angle: test time without training (X12, Stage C)

STATUS: final, 2026-12-23. Reading, web search and small sums only. No model run, no download, no commit.

## Answer in short

**For the size of the scene, the main weakness, I found nothing at test time.** Views of one photo share about 99% of the size error, and no consistency test can see that part: a constant factor on the size is consistent under every zoom, crop, turn or virtual camera step.
What is left is small: one idea for edges only, one rule that says beforehand when asking again is pointless, and one finding about a published test-time method. None of the three is likely to carry a paper alone.

Words: e = ln(predicted / true) of the size of one photo. U = camera not given, K = true camera given. F1 = edge score at a depth jump of .1 in the log, 2 px tolerance.

## Why the errors of views are not independent

- **Measured here** (stored, already seen data): four 5% cuts and a flip move the size by a median sd of .0108, against a median |e| of .063.
- **My sum:** a median of .063 means an sd of about .0934 if the errors are normal. The part that views can average away is (.011 / .0934)^2 = 1.4% of the variance, so the gain is at most 1 - sqrt(1 - .014) = .7%. **Measured here:** +.7% [-.7, 2.1].
- **Measured here:** averaging zooms makes the ensemble 17.6% worse [6.5, 32.0], averaging eight image-pipeline looks 23.5% worse. Those views carry a shift of their own, not noise.
- Errors are independent **by design** only when they depend on something we choose, such as where the grid of 14 px patches falls. That can touch edges and fine shape, never the size.

## Idea 1. Shift the grid instead of adding tokens (edges only)

- **Claim.** Four passes at 1,728 tokens, with the patch grid shifted by half a patch and combined per pixel by a vote (median, not mean), with the size kept from the unshifted pass, give most of the edge gain of one 3,600-token pass without its loss in raw error.
- **Why.** The scene does not know where our grid falls, so that part of the error has no link between passes. Toy sum: edge offset sd 2 px and tolerance 2 px give a hit rate of .68. If half of the variance comes from the grid, four phases lift it to .79; if a tenth does, only to .70.
- **What is at stake, measured here** (untouched MoGe-2 ViT-L, Booster, U, short side 384):

| Split (scenes with an edge score) | Tokens | F1 | Precision | Recall | Raw AbsRel | Aligned AbsRel |
|---|---:|---:|---:|---:|---:|---:|
| confirm (9) | 1,728 | .434 | .758 | .353 | .1299 | .0314 |
| confirm (9) | 3,600 | .551 | .766 | .469 | .1364 | .0320 |
| final (13) | 1,728 | .570 | .841 | .480 | .2201 | .0447 |
| final (13) | 3,600 | .610 | .849 | .519 | .2373 | .0465 |

  More tokens buy edges (+.117, +.040) and cost 5 to 8% raw and 2 to 4% aligned error. Attention cost is about equal: 4 x 1,728^2 = 1.19e7 against 3,600^2 = 1.30e7; the linear parts cost 1.9 times more.
- **Nearest paper.** Phase Marginalization, 2606.08132: four half-patch shifts, plain mean, one depth number (NYUv2 RMSE .6506 to .6277, DINOv3). It has no depth edges, no metric size, no vote and no comparison with more tokens at equal cost. **Averaging over phases is therefore published; what is left here is thin.**
- **Nearest idea already here.** The owner's file lists a "sub-patch shift test" as a next step and drops E74 (patchify-phase anti-aliasing) because the fix needs retraining. Same cause. The difference: this one is the fix without training, with an equal-cost control. E24 (token split) and driver-10 (framing average) aimed at size.
- **Main risk.** The weakness is missing recall. If all four phases miss the same thin objects, a vote brings nothing.
- **Kill test.** No depth maps are stored, so it needs a small model run and the owner's yes: 24 exposed Booster scenes, 8 passes each (4 half-patch phases, 3 whole-patch shifts as a control, 1 with 3,600 tokens), about .1 GPU hour. Dead if one of these holds:
  1. the F1 gain is below half of what 3,600 tokens give (+.059 confirm, +.020 final);
  2. raw or aligned error is more than 1% worse than the unshifted pass;
  3. whole-patch shifts do as well (then it is not the grid);
  4. the plain mean does as well as the vote (then it is the published method).
- **Odds (guess).** 15 to 20% to pass, about 2% to carry a paper.
- **Best case.** Edges like 3,600 tokens at no loss. No gain in size.

## Idea 2. A rule that says beforehand when asking again is pointless

- **Claim.** The most that averaging views can gain follows from numbers known without true depth of the test photo: 1 - sqrt(1 - (spread of the views / usual error)^2), as long as the views have no common shift against the photo.
- **Why, with numbers.** A 5% gain needs a spread of .31 of the error, 10% needs .44. Framings here have .12. My sum from stored shares of the squared error (models .38 to .56, framings about .987, equal error sizes, no common offset): a second **model** cuts the error by 12 to 17%, a second **look** by .3%.
- **Nearest paper.** 2612.32398 measures how depth answers move under zoom, crop and roll. It does not ask what that says about the error on the original photo. The formula itself is textbook (variance of a mean with a shared part); only the use and the numbers are new.
- **Nearest idea already here.** The killed view sweeps, and the "control variate" screen of test-time-3 in round 3, which states the same principle for corrections. This one is for averages and explains the sweeps; it is no new method.
- **Kill test.** Stored sweep rows on the cluster, CPU, under 1 hour, five models. Dead if predicted and measured gain differ by more than 2 points in more than one model for framings, or if the shift check does not flag zooms and pipeline looks, which made things 17.6% and 23.5% worse. The ensemble's framings (.7% against .7%) were seen before the rule was written, so they do not count. Weak test: all framing gains lie between -.1% and +2.7%.
- **Odds (guess).** 60% that it holds for framings, under 5% for a paper of its own, about 40% that it is a useful paragraph in a paper on shared errors.
- **Best case.** One clear sentence: ask another model, not the same model again.

## Idea 3. Finding: painted surroundings help where the model has a common offset

- **Claim.** The published gain of painted surroundings on MoGe-2 (ContextDepth, 2612.15290) sits mostly in the benchmarks where MoGe-2 has one large common offset, so it repairs an offset and does not read the size better.
- **Why, my sums from the paper's Tables S4 and S5** (cropped photos, change of AbsRel, minus is better, painted / painted and selected):

| MoGe-2 | All six sets | Without KITTI | Without HAMMER | Without both |
|---|---:|---:|---:|---:|
| U | -5.0 / -12.6% | **+7.6 / -1.3%** | -20.7 / -22.9% | -5.4 / -7.3% |
| K | -5.1 / -17.3% | -4.5 / -17.6% | -2.5 / -3.2% | **-.5 / -.1%** |

  Computed here earlier from published per-photo results (`hljiang/DIMED`, full photos, no run of ours): MoGe-2 has a mean e of -.198 on KITTI in U and +.199 on HAMMER in K, the two largest of its 14 cells. In U the change per set follows this offset: KITTI (-.198) -51%, DIODE (-.145) -13%, iBims-1 (-.058) -19%, ETH3D (-.012) -4%, NYUv2 (-.006) +24%, HAMMER (+.005) +23%. Six points, looked at afterwards: a hint, no proof.
- **Against it.** For other models the gain stays without KITTI and HAMMER (U: UniK3D -11.2 / -24.5%, Depth Anything 3 -18.8 / -22.5%). The claim is for MoGe-2 only. The sets are crops there, full photos here.
- **Nearest idea already here.** X5.5 (paint more surroundings) was closed because painted surroundings add no new fact. The paper's numbers seemed to speak against that; these sums mostly remove the objection for MoGe-2. X4.K42 gave MoGe-2 one constant, but its own rules say it may not support or close an idea, so its number is not used here.
- **Kill test.** Give both sides (photo, painted photo) their own constant, fitted on the other sets. Claim dead if painting still gains 2% or more in U on full photos. Needs an image generator and MoGe-2, a few GPU hours (guess) and the owner's yes.
- **Odds (guess).** 55% that it survives for MoGe-2, 2 to 3% for a paper; more likely a control in a paper on shared errors.
- **Best case.** It saves the GPU time of building painted surroundings, and gives a fair baseline (one constant) that this kind of paper should report.

## Dropped on paper

- **Turn the virtual camera to read the focal length:** a 10% focal error leaves 1.8% distortion at 26.6 degrees off axis; the model's own shape error is 6 to 7%.
- **Virtual step forward:** size cancels, no signal.
- **Equal objects in one photo, flat ground or horizon to read the shift:** the model's shape error enters the same way; the crossing test failed here even with true depth as reference.
- **Zoom until the focal guess is neutral:** a per-photo de-shrinking, close to E45, E12 and 2611.17903.
- **Object crops as votes:** errors correlate at .79 here (B3).
- **Half turns, removing cues, collage with a reference photo, snapping to usual phone lenses:** break the models, made things worse here, or cannot be tested on our sets.

## To disclose

- One wide text search of mine also returned a few lines from the off-limits folder `experiments/X6_claim1`. Nothing was changed there and nothing of it is used here.
- A second search ran over all of `code`, which contains off-limits folders; no line from them was shown.
- One file-name search of mine ran over the whole disk for more than two minutes, above the 30-second limit. It read names only and has ended.
- All stored data here is already seen data: good for rejecting, weak for supporting.
- I did not look up general work on test-time averaging outside depth.

## Sources

Opened: [2606.08132](https://arxiv.org/html/2606.08132) Phase Marginalization; [2612.15290](https://arxiv.org/html/2612.15290) ContextDepth; [2612.32398](https://arxiv.org/html/2612.32398) framing changes; [2611.17903](https://arxiv.org/abs/2611.17903) focal correction (abstract only).
Seen in search results only: [2312.02284](https://arxiv.org/pdf/2312.02284) PatchFusion; [2503.22351](https://arxiv.org/html/2503.22351v1) PRO; [2403.10516](https://arxiv.org/html/2403.10516v2) FeatUp; [2603.16238](https://arxiv.org/pdf/2603.16238) flip averaging.
Here: `research_reset/architecture_v1/s12/results/summary.csv` and `edges.csv`; `experiments/R1/r10_dimed.json`; the view-sweep results.
