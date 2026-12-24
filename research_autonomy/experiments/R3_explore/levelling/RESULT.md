# other-fields-4: size levelling over cross-scene patch links

**Question.** Do cross-scene look-alike patches give a per-image offset b that predicts the true-focal ensemble's scale error e?

**Verdict: killed on dev. The judge half was never scored (0 looks).** No PLAN.md was written, since nothing was frozen for judging.

## Method
- 200 textured 32 px patches per image at scales 1, .707, .5 of the 384 px image; 392,554 patches from 1,972 images (4 images have none, 16 have fewer than 200).
- Descriptor: 4x4x8 root gradient histogram plus mean Lab colour (no DINOv2).
- Mutual nearest neighbours, never within one scene. Graph built over all images; no truth used to build it.
- ln g = median true-focal ensemble log depth in the patch + ln(patch px / focal px). Huber least squares for b, zero-mean prior sd 0.1.
- Score e - k*b, one k fitted on dev. Six variants tried on dev: all-scale or same-scale matching, keeping 100/50/25% of links. Best: all-scale, 100%.
- Dev: 26 scenes (3 ETH3D indoor, 3 ETH3D outdoor, 10 ARKit, 10 AV2). Judge half: 24 scenes, unused.

## Dev results (protocol: known true intrinsics, raw, no alignment; baseline = true-focal ensemble)
Baseline mean |e| .0701. Gain in percent with 95% scene bootstrap. k is fitted on the same dev data, so every gain is optimistic.

| Links | k | new | gain |
|---|---|---|---|
| appearance (chosen) | -0.10 | .0694 | 1.0 [-1.8, 4.0] |
| random, same degree (seed 0) | -0.30 | .0690 | 1.7 [-2.0, 5.8] |
| image-level similarity (seed 0) | -0.50 | .0664 | 5.4 [-2.6, 12.8] |

Random seeds 0-4: 1.7 to 1.9. Image-level seeds 0-2: 5.4 to 5.9.

| Family (chosen) | scenes | gain % | corr(b, e) [95%] | within-scene corr |
|---|---|---|---|---|
| ARKit | 10 | 7.9 | -.14 [-.30, .03] | .11 |
| AV2 | 10 | -8.1 | -.18 [-.39, .03] | .01 |
| ETH3D indoor | 3 | -3.6 | -.47 [-.59, .17] | -.42 |
| ETH3D outdoor | 3 | -0.0 | .09 [-.29, .43] | .01 |

Links: 23,337; median degree 22; 62% of images have 20 or more (threshold 60%). Keeping only the more similar half drops this to 15%.

## Kill rule
- Correlation below .30 on ARKit and ETH3D: met. It is mostly negative, opposite to the mechanism's sign, in all six variants on ARKit.
- Gain under 5%: 1.0% on dev (the rule names judge; not scored).
- Random links reach half the gain: they exceed it.
- Link coverage: passes narrowly.

## Solver check (truth-free, diag.py)
Links are not noise: robust sd of ln g differences is .63 against 2.30 for random links. Offsets injected with sd .1 are recovered with correlation .91 (slope .28, shrunk by the prior). So the pipeline works; my reading (not tested) is that b mostly carries real size and content differences, not the ensemble's error.

## Caveats
- Hand-made descriptors, not DINOv2 as the idea text says. This kills the cheap version; semantic features were not tested.
- Only three dataset sources, 1,972 frames from 50 scenes. The full proposal (about 100K images, trained scale branch) was not tested.
- Scene ids may not separate physical places (two ARKit videos or AV2 logs of one location).
- No level anchor from "accurate" families: only the zero-mean prior.
- The image-level control's larger gain has a fitted negative k, an interval covering zero, and was not an arm chosen in advance. It is not a finding and was not pursued.
