# GPU sweep result: all six ideas killed (2026-12-23, judge half scored once)
Exposed data, no intrinsics unless stated, frozen ensemble. Gain is the cut in raw |e|. Judge half: 190 images, 24 scenes (ETH3D has only 2 indoor and 2 outdoor).

| Idea | Dev half | Judge half | Bar |
|---|---:|---:|---|
| shared-bias-3: average over 8 image-pipeline looks | -10.8% [-18.7, -3.4] | **-23.5% [-29.7, -17.9]** | 3%, or a family moved .03 toward zero (largest .017) |
| driver-9: pick the most stable zoom | +17.0% [4.5, 27.0] | **-8.7% [-18.6, 0.1]** | 5% |
| driver-10: average over small framing changes | +1.8% [0.7, 2.8] | **+0.7% [-0.7, 2.1]** | 3% |
| driver-12: weight models by their own stability | +9.9% [1.5, 18.0] | **-18.0% [-43.4, 10.2]**, rank correlation .13 | 4% and .20 |
| error-model-5: extrapolate over token count | see `result.json` | MoGe-2 -1.1% [-7.2, 5.1]; MetricAnything -8.9% [-13.1, -5.3] | 5% in both |
| test-time-3: correct by the vertical framing response | see `result.json` | MoGe-2 -4.2%, UniDepthV2 -6.2% against a constant offset | 5% in both |

- Two ideas looked good on the tuning half and lost on the judge half.
- driver-12's parameter t sits at the lowest value of its grid.
- Image-pipeline changes do move predicted scale (median spread .03 for the ensemble, .05 to .07 for UniDepthV2 and UniK3D), but averaging over them makes predictions worse.

## Second check (`CHECK_A.md`, `CHECK_B.md`): all six kills confirmed, numbers reproduced
- **driver-9 is killed by the rule, but its size is not settled.** All 50 scenes together give +6.7% [-4.4, 16.6]. The chosen zoom moves predictions nearer in 48 of 50 scenes, so it helps wherever the base starts too far. It does not beat a constant 3% shift (+0.3% [-10.8, 9.4]).
- **driver-12's -18% comes from one scene** (`playground`). Without it: +1.3% [-7.7, 11.3]. No setting reaches 4% even when chosen on the judge scenes.
- shared-bias-3, error-model-5 and test-time-3 miss their bars even with settings chosen on the judge scenes, apart from fits with free constants per family.
- Correction: the "largest .017" above is the ensemble only. Four single models exceed .03 on the judge half.
- The ETH3D judge half is really three places, because `relief` and `relief_2` show the same corridor.
