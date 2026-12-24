# test-time-1, shift crossing: killed at step 0

**Question.** Can the unknown focal be read from the shift `c` that makes a no-focal MoGe-2 or MetricAnything depth map match a second depth shape?

**Kill rule (from the idea).** Step 0, truth depth as the second shape: gated images under 40% of the pack, or RMS focal error above .04 on them. Stop at the first failure.

## Prerequisite: the shift claim holds
Dev half, saved maps, median over images of the mean absolute log-depth residual (`claim.py`).

| Model, true focal against none | Size of change | Left after one additive shift | Left after one scale |
|---|---|---|---|
| MoGe-2 (three packs) | .040 to .048 | .0002 to .0003 | .009 to .034 |
| MetricAnything | .013 to .068 | .0002 to .0003 | .007 to .014 |

The SfM-focal maps of MetricAnything behave the same way. FoundationGeo does too. UniDepthV2 and UniK3D do not.

## Method
`D_A + c = s * truth`, fitted on medians in 48 patches. `c` is turned into a focal by the closed-form pinhole fit (`test.py`). Six fits were tried (York with noise in A only or in both, plain log-ratio, each with or without Huber) and two truth-free gates, at every threshold. The best is reported, which favours the idea.

## Step 0 on dev: 26 scenes, 1034 images (ARKit 10 scenes, Argoverse 2 10, ETH3D 6)
RMS of ln(focal / true focal).

| | MoGe-2 | MetricAnything |
|---|---|---|
| Model's own focal, all images | .101 | .082 |
| **Best oracle-shape crossing, at least 40% gated (needs <= .04)** | **.138** | **.183** |
| Own focal on a comparable 40% | .126 | .061 |
| Closed form fed the shift from the true-focal map | .041 | .025 |

Best in-sample blend of own focal and crossing, on the gated 40%: MoGe-2 puts weight 0 on the crossing; MetricAnything puts .06 on it and goes from .062 to .061.

Per family, gate applied within the family, best of six fits (own focal on the same images in brackets):

| Family (dev scenes) | MoGe-2 | MetricAnything |
|---|---|---|
| ARKit (10) | .110 (.076) | .129 (.099) |
| Argoverse 2 (10) | .102 (.109) | .078 (.056) |
| ETH3D indoor (3) | .151 (.129) | .103 (.055) |
| ETH3D outdoor (3) | .168 (.066) | .811 (.097) |

No family reaches .04.

## Verdict
**Killed.** The oracle-shape floor is 3.4 to 4.6 times the limit. The judge half (24 scenes) was not used: 0 looks. Steps 1 and 2 and the controls were not run.

## Why, as far as measured
- The fitted shift differs from the shift in the true-focal map by a median .016 to .075 of median depth, depending on family and model (`checks_dev.json`).
- The fit recovers a planted shift on synthetic data (median error .0006 of median depth without noise, .007 with 5% noise).
- A likely explanation, not tested: the model's depth differs from truth by more than one shift and one scale, and the fit absorbs that shape error into `c`.

## Caveats
- The pooled 40% is almost all Argoverse 2 images, because its predicted focal uncertainty is smallest. The per-family table gates within each family.
- The closed form is itself .064 RMS on Argoverse 2 for MoGe-2 even with the true-focal shift.
- The prior on ln f was not implemented; the in-sample blend stands in for it.
- Truth is sparse sensor samples with their own noise. The principal point is taken as central.
- This kills the crossing against truth shape, and so against UniDepthV2 or UniK3D shape as proposed. It does not measure their shift error.
- No PLAN.md: nothing was frozen for a judge look.

Files: `claim.py`, `test.py`, `checks.py`, `write.py`, `result.json`.
