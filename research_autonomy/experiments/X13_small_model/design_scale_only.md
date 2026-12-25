# X13, plan "size only": copy ONE number per photo from the ensemble, leave the shape alone
Plan only, 2026-12-23. Nothing trained, run or downloaded. Nothing starts without the owner's yes. It does not depend on the main test.

**Idea.** A frozen small depth model gives the shape. A small net beside it gives one number per photo: how much to stretch all depths so that they match the frozen four-model ensemble. Most of the error is size: for MoGe-2 ViT-L, AbsRel is .157 raw and .046 once each photo's size is set from the truth (a diagnostic, exposed sets).

**Why it may fail, from our own records.** Size branches trained on true depth learned their places. C1 followed the needed correction with slope .48 on new places at home and .11 elsewhere; it beat "MoGe-2 plus one constant" by only 3.8% [-1.3, 8.4]. Block D was 40% worse than MoGe-2. K5: heads on frozen features gained in 0 of 7 left-out families, so here the size net itself is trained. New in this plan: teachers can label any photo, so places grow from 2,280 to about 67,000.

## Student
- **Shape, frozen:** `microsoft/moge-2-vits-normal`, 35M parameters. **Size net, trained:** a copy of its ViT-S encoder (about 22M) with its size head. Together about 57M; MoGe-2 ViT-L has 326M. At the start the correction is 0, so it begins exactly as the small model.
- **Licence:** weights CC BY-NC-SA 4.0; UniDepthV2 and UniK3D are non-commercial too. So research use only. **Not confirmed:** the licences of the FoundationGeo weights and of the MetricAnything weights (its repository is Apache-2.0). Read both before any release; the owner decides.

## What is copied
- **Copied:** t = median over the pixels of (mean of the four teachers' ln depth, minus the small model's ln depth). One number.
- **Not copied:** point map and lens (sideways distances keep the small model's lens error); the spread between teachers (it does not track the error here: correlations .03 and -.07), stored for the report only.
- **Loss:** L = mean over photos of |c - t|, c = the student's number. **Worked:** teachers say 2.0, 2.2, 1.8, 2.1 m, log mean 2.02 m; small model 1.70 m; t = ln(2.02 / 1.70) = .172. The student says .12: loss .052, output 1.70 x e^.12 = 1.92 m, 5% short of the ensemble.

## Photos (depth labels never used, except in arm C)
| Source | Photos | Places | State |
|---|---:|---:|---|
| C1 training views, seven families | 16,455 | 2,280 | on disk |
| Infinigen2 / OctoSense / ORAD-3D / EgoWalk | 8,000 / 2,808 / 1,160 / 2,856 | 4,000 / 351 / 145 / 238 | on disk; EgoWalk's unconfirmed metres do not matter here |
| Open Images V7, random train photos (listed as CC BY 2.0) | 60,000 | up to 60,000 | **needs a yes:** about 18 GB, to the cluster |

**Kept apart:** by place, never by photo. C1's stop and gate places stay out, with the lists of shared posters and streets. OctoSense and M3ED count as one group; Open Images is split by photographer, if the metadata names them. No fresh, locked or reserved set is touched. The seven exposed sets are scored once, at the end. Bad teacher outputs are caught by the shared check, dropped and counted.

## Steps, each with a number that stops it
0. **Before any training (.5 GPU h).** (a) Time and peak memory on one GPU, batch 1, for the ensemble, each teacher, MoGe-2 L/B/S and the untrained student, which costs the same as a trained one. **Stop** if it is not 8 times faster than the ensemble and 2 times faster than MoGe-2 L. (b) From the stored public records: ViT-S shape with the ensemble's size. **Stop** if its AbsRel is not below MoGe-2 L's.
1. **First small test (4.2 GPU h, photos on disk only).** Train three times, one seed, each time leaving out whole kinds of photos: cars (Argoverse 2, OctoSense); rendered rooms (Hypersim, PanoInfinigen, Infinigen2); off-road and walking (ORAD-3D, EgoWalk). Measure on them the **share copied** = 1 - mean|c - t| / mean|t - k|, k = the best constant from the training photos. **Stop below .30, or if the 95% interval (places redrawn) reaches below .15.** Why .30: ViT-S plus a constant has size error .172, the ensemble .099. If copying errors are independent of the ensemble's (an assumption), .30 gives about .140, level with MoGe-2 L; .15 only equals ViT-B plus a constant.
2. **Full run (13.8 GPU h).** 91,279 photos, batch 96, 2,850 steps, so each photo is seen 3 times (C1 saw most photos 9 to 27 times and was far better on them than on new places). 1,200 tokens, AdamW, C1's schedule, best step chosen on stop places. Three arms, 3 seeds each: **A** copies the ensemble; **B** copies MetricAnything only; **C** same net and steps, no teacher, true depth of the 28,423 photos that have it. C therefore also has fewer places: A against C shows what teacher labels on free photos are worth, not the labels alone.

| GPU hours | Sum |
|---|---|
| Teacher labels, .336 s a photo (measured in K22: 5,032 photos in .47 h) | 31,279 photos 2.9 + 60,000 photos 5.6 = 8.5 |
| Small model's own depth, .05 s a photo (guess) | .4 + .8 = 1.2 |
| Training at 100 photos/s (guess; ViT-L measured 17.2) | step 1: .8; step 2: 9 runs x .76 = 6.8; together 7.6 |
| Timing, scoring | .5 + .1 + .5 = 1.1 |
| **Total** | **about 18.5; hard stop at 27** (26 if training runs at only 50 photos/s). Jobs of 1 to 3 hours |

## Comparison and pass marks (seven exposed sets, raw metres, no camera, no alignment; size error = mean |ln(predicted / true)|, places equal, sets equal)
| Ensemble | MetricAnything | UniK3D | FoundationGeo | UniDepthV2 | MoGe-2 L / B / S | B / S plus a constant from other sets |
|---:|---:|---:|---:|---:|---:|---:|
| .099 | .112 | .124 | .125 | .158 | .141 / .158 / .182 | .155 / .172 |

- **Pass:** A at .141 or lower (mean of 3 seeds), better than ViT-S and ViT-B each plus a constant with intervals above 0, and the speed marks of step 0. Accuracy given up: at most .042 against the ensemble and .029 against the best single model.
- **The ensemble is worth it as a teacher only if A beats B** with its interval above 0; **teachers are worth it only if A beats C.** Differences under about 5% cannot be seen on these sets. If A only ties B, keep B: cheaper labels.
- These sets are exposed, so a pass is a screening result. A claim needs new places and its own registration.

**Worth of a success.** A model with about a sixth of MoGe-2 L's parameters and its size accuracy, for research use, and a way to correct any small depth model without touching its edges. It would not beat the ensemble or MetricAnything. Little is new: MetricAnything already copies from pseudo-labels, MAGE already trains a size branch beside frozen geometry.

**Honest odds (judgement).** Step 0: 75%. Step 1 after that: 35%. Final marks after that: 50%. **All together about 13%.** Better than MetricAnything: under 2%. For scale: MetricAnything's own tuning cut MoGe-2 L's error by a fifth; the same cut takes ViT-S to about .145, just short of the mark.

**Weakest point.** Small encoders read size badly: in four model families the small version has 1.3 to 1.7 times the size error of the large one. More photos may not cure that. Step 1 tests carry-over, not this limit; only the full run does.
