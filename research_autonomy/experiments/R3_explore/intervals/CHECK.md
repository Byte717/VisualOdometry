# Check of error-model-3 (second agent)

**Verdict: killed. The test is sound and the kill holds.** Code: `check.py` (own loading, fit, quantile and scoring). Raw, no intrinsics, exposed data, 9 held-out families, 2942 judge images.

| Kill rule (nominal 80%) | bar | test.py judge | my judge | my dev |
|---|---:|---:|---:|---:|
| 1. Hierarchical coverage, % | >= 75 | 90.6 | 90.6 | 89.6 |
| 2. sigma(x) width saving at matched coverage, % | >= 10 | -8.0 | -8.0 | -7.9 |
| 3. Keep-70 gain in abs e, % | >= 15 | 6.8 | 6.8 | 10.1 |

## Looked for, not found
- Leakage: sigma and q come from the dev half of the other 8 families only. Labels of the judged half enter only the matched-coverage diagnostic, which the kill rule asks for.
- Order: PLAN.md 01:19:18, judge run 01:19:42, test.py unchanged since 01:18:44. One logged judge look.
- Ids, signs, field of view: all correct. No image dropped, no member missing, no duplicate id. Image orientation cancels in the focal variance.

## Could the kill be wrong?
- Published and pack member disagreement is the variance of each member's e, so it uses the truth mask. A truth-free version on the pack families: saving -7.3, keep-70 6.3.
- Focal term removed: -7.0, 6.9. sigma fitted for width instead of likelihood: -3.5, 6.6 (depth only: -4.8, 6.9). None gets near either bar.
- Dropping any one family: saving -10.7 to -1.8, keep-70 3.3 to 9.2. No single family causes the kill.
- Resampling whole families: saving -8.0 [-19.2, 4.1], keep-70 6.8 [-1.1, 14.2]. Both upper ends are below the bars.
- The keep-70 bar is reachable: ranking by true error would give 45.8.
- Reason: within a family sigma(x) barely ranks error (judge Spearman -.29 to .39, DDAD negative in both halves).
- Focal term alone, on the 3 families that have it: keep-70 23.9 on dev, 4.2 on judge. It did not repeat. The camera half of the idea is still weakly tested.

## Corrections to RESULT.md
- "Per-family under-coverage is a real problem" is right, but ARKit at 61% rests on 10 scenes, 95% interval [47, 74], which includes the 65% bar. DIODE at 51% under constant width is the clearer case. With the width-fitted sigma the judge half meets the stop condition (80.0% mean, lowest family 68%); dev does not (63%).
- The hierarchical step does little here beyond asking for a higher level. Pooling images and asking for 90% gives coverage 92.7%, lowest family 75%, width .463. Hierarchical constant: 92.1%, 73%, .446.

## Seen after the fact, not a claim
One sigma threshold over all families, keeping 70%, lowers abs e by 20.4% on judge (dev 20.6; family bootstrap [5.2, 32.4]). 11.7 points of that come only from refusing more images in the hard datasets (DIODE, ETH3D, DDAD, HAMMER). It is not the registered rule, which is within families, and it does not change error on all images.

Judge half was computed twice by check.py while I wrote it (settings were not tuned between runs); one line logged with note "check".
