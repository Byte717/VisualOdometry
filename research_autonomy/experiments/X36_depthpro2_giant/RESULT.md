# X36 result: on whole photos with the true camera, the largest Depth Pro 2 is ahead of MoGe-2; the lead hangs on KITTI

2026-12-25. **Verdict (R4): "yes, one", after Amendment 1 (acafe75), written after a U-only control failure and before any whole-photo error was read.** Rules frozen in 032bc64 before any number. All photos were used before [E]; DIODE was not run again and keeps its published errors. Output `judge.out.txt`, descriptions made afterwards `extra.out.txt`, blind recount `recount/`.

| True camera for both, over MoGe-2, gain in size error % | Cut (published) | Whole | Whole minus cut, points |
|---|---:|---:|---:|
| **Depth Pro 2, largest** | 8.8 [−5.9, 21.2] | **19.5 [7.6, 29.9], ahead, 20 of 20 seeds** | 10.7 [7.8, 14.7] |
| MetricAnything | −12.0 [−19.7, −5.7] | −12.1 [−18.6, −6.7] | −.1 [−2.4, 2.6] |
| UniK3D-L | −2.4 [−19.2, 11.0] | 8.2 [−5.2, 19.3] | 10.7 [6.5, 15.4] |
| FoundationGeo-1.1 | −15.0 [−31.3, −2.4] | −4.3 [−18.0, 6.9] | 10.8 [7.3, 15.2] |
| UniDepthV2-L | −33.9 [−54.1, −17.8] | −28.1 [−45.7, −13.9] | 5.8 [2.2, 10.3] |

Size error: Depth Pro 2 .084 cut, .079 whole; MoGe-2 .092 cut, .098 whole.

## What the lead hangs on
- **KITTI:** without it 13.1 [−1.7, 25.8], not shown. Without any other single set it stays ahead (lowest without HAMMER: 11.1 [3.1, 18.2]; without DIODE, that is on the six sets really run, 22.2 [8.4, 33.9]).
- **KITTI and HAMMER together carry it** (afterwards): without both the point value is .2.
- **By set:** ahead on KITTI 62.8 [52.2, 71.4] and HAMMER 43.5 [1.1, 63.1]; **behind on NYUv2 −68.7 [−87.5, −52.3]** (.084 against .050); not shown on ETH3D, iBims-1, DDAD, DIODE.
- **Sets as the sample** (afterwards, X29b's method): 18.6 [−25.6, 47.3], not shown; better on 6 of 7.
- **Where the change comes from:** on KITTI the whole photo helps Depth Pro 2 (.079 to .033) and hurts MoGe-2 (.036 to .088). Over the seven sets Depth Pro 2 gains 6.0 [4.4, 7.5] over its own cut photos, MoGe-2 loses 6.6 [3.7, 9.9].

## Without the camera: description only, no class
**Control C1 without the camera FAILED: iBims-1 .0056 (5 photos), limit .005** (all 179: .0017, limit .002). Over MoGe-2 14.3 [6.6, 21.1] whole, 23.7 [17.2, 29.5] cut; over MoGe-2 plus the constant 7.1 [−3.0, 15.9] whole, 17.1 [8.7, 24.5] cut. **The gap on iBims-1 is unexplained.** It lies in the makers' focal estimator, which the rows with the true camera do not use. Not the cause: 8-bit rounding (no change); other weights (0 of 200 tensors differ from the makers' file). Other number formats move the estimator as much as the published runs differ over all photos (.0014 both), but on iBims-1 by .0013 against .0055.

## Controls
C1 with the camera .0007, no set above .0011; C2 +.0953; C3 no photo lost of 3,554, none missing; C4 same measured points, fed size and angle everywhere.

## X29's D3, set before this run
"If the giant did not move": K 14.4 [2.0, 25.2] ahead; measured 19.5, ahead. U 18.4; measured 14.3 (description). U over the constant 11.5 [1.9, 19.9]; measured 7.1 [−3.0, 15.9] (description).

## Blind recount
One fresh agent, own program and draws, no sight of rules, program or result: 19.5 [7.5, 30.1], ahead, 20 of 20; without KITTI 13.1 [−2.0, 25.8]; cut 8.8 [−6.2, 21.3]; change 10.7 [7.8, 14.6]; sets as the sample 18.6 [−25.6, 47.3]. All points equal, all classes equal, interval ends within .9.

## Forecast (R8) against the result
Yes 45%: came true. Ahead without the camera 85%, over the constant 65%: no class (control failed). C1 holds 90%: **missed.** First idea for the cause (8-bit rounding): **wrong.**

## What may be said (R6)
"On whole photos one of the five models run again, the largest Depth Pro 2, is ahead with the true camera", with its interval and that it hangs on KITTI. Never "one of 18" and never "only one": 13 of the 18 were not run again. "None of 18" stays for the published runs on cut photos.

## Cost
Five jobs, .75 GPU h of 3. Weights and code: Apple, research only, not redistributed.
