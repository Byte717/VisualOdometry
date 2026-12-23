# Check of error-model-4: kill confirmed

**Reproduced.** `test.py dev` and `setlevel.py dev`, rerun in a scratch copy, give byte-identical output. `check.py` (own closed-form estimator, own scorer, no code shared with `setlevel.py`) gives the same dev numbers: equal .0972, truth-free .0977 (-0.6%), ceiling .0844 (+13.1%).

**Judge half, two logged looks** (published results, no intrinsics, raw, macro mean |e|, 908 scenes; weights frozen on dev, as the idea asks)

| | macro abs e | gain %, 95% scene bootstrap | sets worse |
|---|---:|---:|---:|
| Equal weights | .1009 | 0 | |
| Truth-free set weights | .1028 | -1.9 [-4.3, +0.7] | 3 of 7 |
| Control: weights fitted WITH truth on the dev half of the same set | .0894 | +11.4 [+6.0, +16.4] | 1 of 7 |

All three kill conditions fire on the judge half too.

**Could the kill be wrong?** Dev-half variants, no truth in the weights:
- Damping t times 0.1, 0.3, 3: -3.8, -2.3, +0.3%. Mean squared difference instead of variance: -0.3%.
- Local weights from 200 neighbours in predicted field of view and median depth (a stand-in; DINO features were not run): -2.7%.
- Pack data (ETH3D in/outdoor, ARKit, Argoverse 2; 26 scenes): set weights +0.6%, local +1.7%. Both under the 4% bar.

**Why it fails.** The estimated private variance does not rank the members: mean rank correlation with their true |e| is .06 over seven sets, and -.8 on NYUv2. Bias is only part of it: with each member's set bias removed using truth, the same weights gain +0.8%. Inverse weights from the TRUE total variance gain only +3.3%, also under the bar. The room is real (the control transfers to new scenes), but reaching it needs labels from the same dataset.

**Problems in the test, none change the verdict**
- Killed on dev alone, with variances estimated and scored on the same scenes. That favours the idea; the split asked for is worse (-1.9%).
- No PLAN.md was written, although the README asks for one before a judge look; the tester made no judge look.
- lib.py treats each DDAD and NYUv2 image as its own scene, so those intervals are probably too narrow.
- No leakage: weights see only row-centred differences. No image is dropped (4,325 of 4,325 have all four members). No judge look had been logged before this check. On the pack's ETH3D dev images, mean of member e and the pixel ensemble differ by .001 (median).

**Verdict: killed.** The DINO local version stays untested; its precondition failed on both halves.
