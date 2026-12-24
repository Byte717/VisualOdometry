# Check of camera-2 and driver-11

**Verdicts: both killed.** The tester's numbers reproduce exactly. One claim was wrong: driver-11 was not blocked. I ran it properly and it still fails.

`check.py` is new code. The tester's original `check.py` is kept inside it as `tester_intervals` (reproduces `spearman_ci_dev.json` exactly). Two judge looks were added, both noted "check". Protocol: raw, no focal given.

## camera-2
- **Implementation is right:** O formula, focal sign, horizontal FOV on portrait frames, id matching. No image dropped, no truth used at prediction time.
- **O does not predict focal error.** Spearman for MetricAnything and FoundationGeo is -.10 to +.09 on dev and -.19 to +.20 on judge; the rule needs .25. Removing each dataset's median focal bias does not rescue it (-.23 to +.24).
- **The kill is not caused by an unstable fit.** The best fit on the dev scenes themselves picks r = 0, so O is unused. That fit gains 8.1% [0.3, 14.7] by almost dropping the two ray-head models, and makes ARKit and Argoverse about 26% worse.
- **Judge half, tester's parameters:** .0864 to .0993, -14.9% [-18.9, -10.9]. ARKit -42%, Argoverse -57%, ETH3D outdoor -2.8%, indoor +2.8%.

## driver-11
- **The solver can be rerun offline.** The free solve's depth map and focal fix the data term, up to the solver's own residual. Fed the true focal, my re-solve matches the stored true-focal maps: the changes in e correlate .9997, with a median gap of .0001.
- **Real regularised solve, MetricAnything, four-model consensus focal, held-out prior weight:** dev -17.4% [-26.8, -7.9], judge -0.1% [-7.8, +5.0]. The rule needs +5%. On ARKit and Argoverse the fit chose no prior.
- **The best weight fitted on dev itself is zero.** The tester's two-ray-head consensus is worse still (-41% on dev, exploratory run, not in `check.py`).
- **Not a dead mechanism.** With the consensus focal taken as given, dev ARKit gains 22% and Argoverse 8%, but ETH3D loses 46% outdoors and 17% indoors. The true focal gives +19% overall. The consensus focal is the weak part, not the solve.
- **Why:** mean |ln focal error| on dev, MetricAnything against the consensus (exploratory run): ETH3D indoor .042 / .069, outdoor .071 / .112, ARKit .087 / .043, Argoverse .050 / .022. O does not tell these cases apart.

## Process notes
- The README does not say a test may stop on dev. It made no difference here.
- `PLAN.md` was written after the dev run. The tester disclosed this, and the printed judge record.
- KITTI, the case that motivated driver-11, is not in the pack. MoGe-2 there is untested, but the rule is on MetricAnything.
