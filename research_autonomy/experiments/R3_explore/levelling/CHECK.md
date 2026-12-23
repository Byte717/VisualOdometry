# Check of other-fields-4 (size levelling)

**Verdict: killed stands.** It now also fails on the judge half. DINOv2 features, which the idea names, are still untested.

Protocol: known true intrinsics, raw, baseline = true-focal ensemble. Code: `check.py` (own errors, link count, solver and scoring).

| Half | base | new | gain % [95%] | corr(b, e): ARKit / ETH3D indoor / outdoor / AV2 |
|---|---|---|---|---|
| dev, k fitted | .0701 | .0694 | 1.0 [-1.8, 4.0] (their interval) | -.14 / -.47 / .09 / -.18 |
| judge, k -.10 frozen | .0729 | .0730 | -0.1 [-2.0, 1.7] | -.06 / .24 / -.37 / .02 |

- **Reproduced.** Dev numbers match to the printed digits. Sign, focal scaling, portrait images and same-scene exclusion are right. No truth is used to build links. No image is dropped. The log had 0 looks before this check.
- **Judge looks: 3 log lines, all mine**, noted "check": main, random links -1.3% [-3.8, 0.9], image-similarity links **-16.0% [-24.5, -8.4]**. The image control's 5.4% on dev was overfitting.
- **The right sign gives nothing.** The dev gain needs k = -0.10. With k >= 0, as the mechanism requires, the best k is 0. The ARKit gain and AV2 loss are a family-level shift (mean b -.09 and +.06).

## Problems in the test
1. The descriptor was changed from DINOv2 to hand-made with no PLAN.md. The weights were not available, and the result file says so.
2. The solver check is misleading. The .91 is for the difference between two solves, where the nuisance cancels. The usable b correlates .23 with the injected offsets.
3. The 5% gain bar could hardly be met with these links. Even if link noise were independent of the image, the gain would be 3.5%. The correlation rule did have power on ARKit (.59 expected in that case).

## Why it fails (uses truth, diagnosis only)
- Removing the true error from every image leaves b almost unchanged (correlation .98). The part of b due to the error has sd .028, against .136 for the rest. This confirms the tester's untested reading: b is real size difference.
- That difference belongs to the image, so more links do not average it out: sd .122 over all images, against .047 when residuals are shuffled between links.
- Link size disagreement is .63. With the real residual structure, it must fall to about .07 before the dev gain reaches 5%.

## Rescues tried on dev (none near 5%)
Links within indoor or outdoor only: 1.8%. Within a family: 0.7%. More similar links only: at most 1.2%. Prior sd .03 to 1: at most 2.5%, with the wrong sign. A second descriptor with twice the context (link sd .54): 0.3%.

## Limits
- Three ETH3D scenes per family on dev, two on judge.
- Semantic features could do better, but would need look-alike patches to agree in metres about nine times more closely.
