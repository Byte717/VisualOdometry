# error-model-3: intervals for metric scale on a family never seen

**Question.** Do hierarchical conformal intervals keep 80% coverage on a held-out family, and does sigma(x) (member disagreement in depth and focal length) make them shorter and support abstention?

**Method.** `PLAN.md` (frozen before the judge half), code `test.py`, numbers `dev.json`, `judge.json`. Calibration: dev-half scenes of the other 8 families. Evaluation: the held-out family. Protocol: raw, no intrinsics, common pack or published per-image e, all data exposed. Point prediction: the frozen ensemble, unchanged.

## Headline (mean over 9 held-out families; 95% scene bootstrap)
| | dev | judge |
|---|---:|---:|
| Coverage, hierarchical, sigma(x), % | 89.6 [86.5, 92.6] | 90.6 [87.0, 93.6] |
| Coverage, hierarchical, constant, % | 89.8 [86.1, 93.2] | 92.1 [88.4, 95.1] |
| Coverage, image-level, sigma(x), % | 80.0 [76.1, 83.7] | 80.8 [76.7, 84.8] |
| Coverage, image-level, constant, % | 81.2 [76.1, 85.5] | 80.3 [76.5, 84.1] |
| sigma(x) width saving at matched 80%, % (bar >= 10) | -7.9 [-15.0, 2.2] | -8.0 [-17.2, 0.8] |
| sigma(x) width saving as calibrated (coverage not matched), % | 3.3 [-4.0, 10.2] | -2.0 [-10.3, 5.4] |
| Keep 70% gain in abs e, % (bar >= 15) | 10.1 [3.6, 14.4] | 6.8 [1.1, 10.8] |
| Keep 70% gain, mean of family gains, % | 9.2 [4.1, 13.5] | 6.1 [1.3, 9.3] |

Images: dev 2982, judge 2942. No failures or dropped images.

## Judge half per held-out family (coverage % / mean log width)
| family | judge images / scenes | dev scenes | hier sigma(x) | hier constant | image sigma(x) | image constant | matched width sigma(x) / constant | keep-70 gain % |
|---|---|---:|---|---|---|---|---|---:|
| ARKitScenes-video | 400 / 10 | 10 | 81 / 0.296 | 95 / 0.432 | 61 / 0.207 | 80 / 0.280 | 0.207 / 0.286 | 6.9 |
| Argoverse2 | 400 / 10 | 10 | 100 / 0.351 | 100 / 0.479 | 100 / 0.260 | 100 / 0.322 | 0.246 / 0.317 | 9.8 |
| DDAD | 500 / 500 | 500 | 91 / 0.460 | 98 / 0.477 | 77 / 0.335 | 82 / 0.302 | 0.322 / 0.315 | -12.5 |
| DIODE | 420 / 10 | 10 | 83 / 0.720 | 73 / 0.383 | 73 / 0.539 | 51 / 0.265 | 0.505 / 0.253 | 3.8 |
| ETH3D | 138 / 4 | 6 | 95 / 0.678 | 90 / 0.431 | 81 / 0.479 | 69 / 0.292 | 0.475 / 0.285 | -2.0 |
| HAMMER | 384 / 3 | 4 | 81 / 0.470 | 78 / 0.381 | 74 / 0.356 | 69 / 0.266 | 0.329 / 0.252 | 18.3 |
| KITTI | 323 / 14 | 14 | 100 / 0.377 | 100 / 0.479 | 98 / 0.276 | 98 / 0.315 | 0.264 / 0.317 | 6.1 |
| NYUv2 | 327 / 327 | 327 | 94 / 0.330 | 98 / 0.477 | 86 / 0.241 | 94 / 0.308 | 0.231 / 0.315 | 1.3 |
| iBims-1 | 50 / 50 | 50 | 92 / 0.412 | 98 / 0.476 | 78 / 0.295 | 80 / 0.294 | 0.288 / 0.315 | 23.7 |

## Verdict: KILLED
- Rule 1 (hierarchical coverage >= 75%): passes, 90.6%. It over-covers, as expected: with 8 families and 1/9 mass at infinity the nominal 80% is the 90% point of the calibration data.
- Rule 2 (sigma(x) at least 10% shorter): **fails**. At matched coverage it is 8.0% *longer* than a constant width (dev 7.9%).
- Rule 3 (keep-70 gain at least 15%): **fails**, 6.8% (dev 10.1%). DDAD gets worse when the "confident" images are kept.
- Stop condition (image-level already good enough): not met. Image-level sigma(x) averages 80.8% but its lowest family is ARKit at 61% (bar 65%). So per-family under-coverage is a real problem; this sigma(x) does not solve it.

## What remains (descriptive, not a registered claim)
A constant hierarchical interval covers at least 73% in every judge family, at mean log width 0.446. That is the known method applied as is, and wide.

## Caveats
- Nine exposed public families are not a random draw of future datasets; family exchangeability is an assumption. Some of them may have influenced the member models.
- The focal term is available for only 3 of 9 families, so the camera part of the idea is weakly tested. c is fitted to 0 in several folds.
- Published families use the mean of member e as the ensemble e (median difference from the exact ensemble on pack images 0.0044 dev, 0.0059 judge).
- ETH3D has 4 judge scenes and HAMMER 3; their per-family numbers and bootstraps are very unstable. Bootstraps hold calibration fixed and do not resample families.
- Only one sigma(x) form was tried, as written. No variant was searched.
