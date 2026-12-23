# Check of test-time-1 (shift crossing): kill confirmed, margin was overstated

**Reproduced.** Rerunning `test.py` gives the saved rows exactly (2,068 rows, difference 0). No judge looks, by the tester or by me. Everything below is the dev half: 26 scenes, 1,034 images, no intrinsics given, raw metric depth.

**Code against idea.** Signs, field of view to focal, portrait images, id matching and the closed form are right. No image was dropped before the gate. Truth is used only as the oracle B, which step 0 asks for.

**Problems in the test**
1. **The prior on ln f was left out**, although it is part of the method. With it, the RMS on the gated 40% (best in-sample weight) is .049 for MoGe-2 and .047 for MetricAnything, not .138 and .183. Still above .04, but by 1.2 times, not 3.4 to 4.6. The prior alone gives .049 and .052, so the crossing adds almost nothing.
2. **MetricAnything's .183 comes from outliers.** At exactly 40% gated its RMS is .190; without two runaway images of 414 it is .111 (median .080). My bounded solver gives .076. The .811 for ETH3D outdoor is .147 with the bounded solver.
3. **"Truth is the floor" was assumed.** Errors shared by A and B could cancel, so I also ran the real pairs.
4. The shape-error explanation was untested. It is tested below.

**Independent check (`check.py`, own solver)**

| | MoGe-2 | MetricAnything |
|---|---|---|
| Control: B = own true-focal map + 5% noise, RMS shift error in ln f | .004 | .003 |
| B = truth, no prior, RMS ln f on gated 40% | .143 | .076 |
| Images where the true-focal shift fits truth better than no shift (control .96, .91) | 34% | 65% |
| Mean abs ln f against geometric-mean focal, B = truth, weight from other families | -17% | -8% |
| Same, B = UniDepthV2 / UniK3D | -17% / -32% | -3% / -4% |
| Mean abs e with the crossing shift, B = truth (no focal: .083, .087) | .116 | .108 |
| Same, B = UniDepthV2 / UniK3D | .106 / .111 | .108 / .105 |
| Mean abs e of the true-focal map | .073 | .071 |

(Percentages: positive = better.) All four pairs combined, best in-sample blend: +6.3% [-10.5, +13.7] on focal. Step 2 needs +15% with a lower bound above 0.

**Why it fails.** The solver works when the signal is there. On real maps the shape misfit to truth is about 6 to 7% of depth, and the right shift does not reduce it for most MoGe-2 images. The best-fitting shift mostly absorbs other shape error.

**The one way under .04.** Converting shift to focal with the stored true-focal map (an oracle), with an in-sample prior weight, gives .029 and .039 on the pooled gate. That subset is 92 to 94% Argoverse 2; gating within each family gives .051 and .050. Not a pass.

**Bright spot, not a pass.** On Argoverse 2 alone, MoGe-2 with UniDepthV2 as B lowers abs e by 20%, but ARKit gets 41% worse and ETH3D 36 to 53% worse.

**Verdict: killed.** It fails step 0 as written and would fail step 2 even with truth as the second model. Quote .049 and .047 (with prior) or .143 and .076 (without), not .183.

**Limits.** Dev half only. The prior on B's own shift error was not modelled separately; the fitted noise width stands in for it. The frozen ensemble was not rerun with a new focal, because no focal estimate with a weight chosen on other families beat the geometric mean.
