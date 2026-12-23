# camera-1 (Test A) and contrarian-3 (framing): saved data only

All data exposed. No intrinsics. |e| = mean |ln(pred/truth)|. Method frozen in `PLAN.md`; numbers in `dev.json`, `judge.json`, `result.json`.
Judge-half scenes: pack ETH3D 4 (2 indoor, 2 outdoor), ARKit 10, Argoverse 10 (938 images); benchmarks DDAD 500, NYUv2 327, iBims 50, KITTI 14, DIODE 10, ETH3D 4, HAMMER 3 (2,142 images). Dev pack: ETH3D 6, ARKit 10, AV2 10. No failures.

## camera-1, Test A: what if each member's focal error were the camera's average?

Gain over the frozen ensemble, %, scene bootstrap. This is an oracle ceiling (it uses true focal of other scenes), not a method.

| | kill metric (ETH3D, ARKit) | ETH3D in | ETH3D out | ARKit | AV2 |
|---|---:|---:|---:|---:|---:|
| Same-camera mean focal error | **4.8 [-0.8, 9.5]** | 19.1 | 0.7 | -0.2 | 25.0 |
| Control: true focal, same arithmetic | 17.1 [10.2, 23.9] | 30.7 | 7.7 | 15.0 | -5.2 |
| Control: real true-focal maps | 17.1 [11.1, 23.0] | 22.7 | 8.0 | 18.9 | 5.2 |

**Verdict: killed** (threshold 5%). Dev gave 12.0 [-4.4, 23.5], from ETH3D alone (ARKit 1.1).
- The margin is 0.2 points and depends on the reading of "averaged over ETH3D and ARKit", fixed in the plan. Weighting ETH3D indoor, outdoor and ARKit as three families gives about 7%, and `lib`'s four-family macro (with AV2) gives 8.2 [3.9, 12.2].
- Under any reading ARKit, the only family here with many scenes, gains nothing, while true focal gains 15 to 19%. The ETH3D gain comes from two indoor scenes (relief, relief_2, apparently one subject).
- Why: on ARKit the focal error is largely a camera-level bias for some members. Share of mean d^2 that is the camera mean: MetricAnything .78/.60 (narrow/wide), FoundationGeo .83/.18, UniDepthV2 .00/.92, UniK3D .01/.00. Making a model consistent within a camera does not remove that bias.
- The shift rule assumes depth moves one-for-one with focal. The measured slope of (e_K - e_U) on -d is .50 to .73 (correlation .89 to .99). The oracle-focal control still lands close to the real K maps overall.
- Test B (dolly pairs) was not run, so the dolly half is untested.

## contrarian-3: how much no-intrinsics error is constant per camera set-up?

"Camera" here is a natural set-up (a dataset; ARKit split in two). It is **confounded with content and ground truth**.

| Judge half | constant share of mean e^2 (debiased) | \|e\| after removing the other scenes' camera mean |
|---|---:|---:|
| Seven benchmarks, mean of four members' e (approximates the ensemble) | .20 (.13) | 1.4% [-15.0, 11.1] |
| Pack, exact ensemble (4 set-ups) | .38 (.36) | 19.0% [12.3, 25.3] |
| Benchmarks, MetricAnything / FoundationGeo / UniDepthV2 / UniK3D | .08 / .16 / .27 / .30 (.00 / .11 / .22 / .25) | -11.7 / 7.2 / 14.4 / 9.3% |
| Benchmarks, MoGe-2 (not a member) | .22 (.13) | 6.5% [-1.8, 14.3] |

Per family, mean of four: DDAD -0.6, DIODE 15.2, ETH3D 13.6, HAMMER -26.2 (3 scenes), KITTI -2.7, NYUv2 11.7, iBims 9.7%. Pack: ETH3D in 22.4, out 10.8, ARKit 30.7, AV2 -3.6%.

- Model x camera sd of e, four members, seven set-ups: **.061** (camera main effect .073, model .045). Above the .03 line, but on natural cameras this mixes camera with content.
- Same camera, different content: DIODE indoors -.158 (3 scenes) against outdoor -.056 (7); pack ETH3D indoor .088 against outdoor .041. So a set-up's "constant" is partly content.
- MoGe-2 on KITTI is nearly all constant (removal 63%), but the four-member mean there has bias -.008.

**Verdict: inconclusive.** The kill rule needs virtual cameras (ranking agreement on them), which need new model runs. What saved data shows: a constant per set-up is a minority of the squared error (.13 to .38 for the ensemble), large on some pack sets and near zero in net effect across the seven benchmarks. The selection step was not tested.

## Caveats
- Both halves are exposed and reused. Few scenes: ETH3D and HAMMER intervals mean little.
- Intervals resample scenes with the camera means held fixed, and not cameras, so they are too narrow.
- Judge looks: camera-1 three calls (test and two controls), contrarian-3 two (benchmarks and pack control). Focal split, coupling, shares and model x camera sd were computed once on the judge half in the same run.
