# Check of the deshrink test (second agent)

Protocol: exposed data, no intrinsics, raw scale, |e| per scene, family, then families. `check.py` builds its own table and uses its own fits. It imports nothing from `test.py` or `table.py`. The tester's original `check.py` is kept verbatim at the bottom of the new one (`python check.py build`).

| Idea | Final | Reproduced, judge | Why it dies |
|---|---|---|---|
| error-model-2 | killed | +0.6 [-3.0, +3.6] | Even k and mu0 fitted on the scored half itself reach only +3.0 (dev) and +2.9 (judge); the bar is 5 |
| contrarian-1 | killed | -1.1 [-6.4, +3.2] | The same ceiling is +2.4 and +1.6; the bar is 4 |
| driver-16 | killed | -2.7 [-8.7, +1.5] | Negative when a family is held out; slope intervals include 1 |
| weak-supervision-3 | killed, for a different reason | +14.4 [+10.6, +17.8] | The curve fails on families outside the pack |

## What was wrong or weak in the test
1. **The stated reason for killing weak-supervision-3 is weak.** The onset distance is not identified. For ETH3D+AV2, every onset from 0.2 to 50 m is within 1% of the best dev loss; for ARKit+AV2, 0.2 to 11 m. The two fitted curves (onsets 16.2 m and 0.26 m here) differ by at most .011 between 2 and 20 m, though by .054 at 1 m. One shared onset of 1.02 m costs 0.11% and 0.01% of dev loss and gives +14.0 [+10.0, +17.7] on judge. The rule fires as written, but it does not show that the curve is unstable.
2. **The test that matters was available and not run.** The pack-fitted curve can be scored on the six public sets, which the idea text thought impossible for HAMMER. Fitted on pack dev, macro gain: dev -14.3 [-41.1, +2.6], judge -5.8 [-20.8, +5.1]. iBims-1 -46 / -27, DIODE -22 / -12, HAMMER -13 / +3, NYUv2 +1 / +10. With nine families, leave one out: -4.9 [-17.3, +4.4] dev, -1.3 [-8.9, +4.3] judge.
3. **Reason for the failure:** near-range error has no common sign. Mean signed e on dev where the predicted median is under 5 m: HAMMER +.168, ARKit +.103, ETH3D +.050, NYUv2 +.038, iBims-1 -.036, DIODE -.117. This is the risk the idea named itself.
4. **A definition mismatch remained after the tester's fix.** `PLAN.md` says pack p was moved to truth pixels to match the public rows. That holds for v but not for p: `lpm` is a whole-map median. Using `lp` (truth pixels) instead: error-model-2 +1.4 dev, +1.0 judge; contrarian-1 -0.4 and -1.0. No verdict changes.
5. The judge-half slopes were computed outside `lib.judge`, so that look is not in the log. It is disclosed in `RESULT.md`.

## What was right
- Signs, units, id matching, scene halves, held-out fits and equal family weights. My table equals `table.pkl` to 5e-7 on all 5,924 rows. No image dropped.
- Frozen hashes still match, and the 14 logged looks match the report. No truth value enters a prediction. Truth pixel locations do (they skip sky), which favours the ideas.
- Without HAMMER the ceilings fall to +1.3 / +0.5 (error-model-2) and +1.0 / +0.4 (contrarian-1).

## Simple controls for weak-supervision-3
A constant applied only where the predicted median is under 5 m gives +11.0 [+6.0, +15.5] on judge (dev +4.1 [-1.4, +9.4]), and the tester's line gives +11.1. Most of the pack gain is "ARKit and ETH3D indoor read too far".

## Limits
- Points 1 to 3 are post hoc. Public-set base is the mean of member errors, not a per-pixel ensemble.
- The public-set intervals include 0, so the claim is "no transfer gain, with large losses on iBims-1 and DIODE", not "proven harmful overall".
- The trained logit-adjusted version of contrarian-1 is untested.
- This check added 16 judge looks (4, 4, 2 and 6 in table order), all with "check" in the note; ceilings were fitted on the judge half on purpose and are upper bounds, not results.
