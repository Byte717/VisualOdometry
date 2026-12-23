# Check of camera-1 (Test A) and contrarian-3 (framing)
All data exposed. No intrinsics, raw, |e| = mean |ln(pred/truth)|, gains in %, scene bootstrap. Code: `check.py` (own implementation).

**Reproduction.** Rerunning `test.py` on the judge half gives `judge.json` exactly. My own code gives the same kill metric, 4.8 [-0.6, 9.6].
Sign, field of view to focal (against K, all 1,972 images), portrait frames, id matching and averaging are correct. No image dropped, no failures.
Five tester judge calls, as reported. `test.py` was saved 20 s after `dev.json`; the only change in output is an added debiased share, so nothing was retuned.

## camera-1, same-camera half: killed, but the 4.8 against 5 is not a precise result
| Judge half | mean of the two gains (frozen reading) | gain of the mean error | three equal families |
|---|---:|---:|---:|
| Test A as run | 4.8 [-0.6, 9.6] | 5.4 | 7.0 |
| Camera mean from the other scenes of both halves (less noise) | 1.9 [-2.8, 6.3] | 2.4 | 3.6 |
| Shift scaled by the slopes measured on dev (.59 to .73) | 4.5 [0.5, 8.2] | 5.0 | 6.3 |
| Focal replaced by the image's own scene mean | 1.9 [0.4, 3.3] | 2.1 | 2.6 |
| True focal | 17.1 [10.1, 24.0] | 17.3 | 18.0 |

- **For the kill.** ARKit, the only kill-metric family with many scenes, gains -0.2 over all 20 scenes, while true focal gains 19.5. The loss groups frames of one shot, so by itself it sees only the own-scene spread, worth about 2.
- **Against it.** Over all 24 + 26 scenes (post hoc, includes dev) Test A gives 8.8 [-5.9, 18.6]. This is ETH3D outdoor only (+37.5, 5 scenes; indoor is -11.0). Without `meadow` it is 5.1 [-9.5, 16.1].
- ETH3D indoor is +19 on judge and -46 on dev, so the judge gain there is two scenes, not an effect.
- AV2's +25 is bias cancellation: true focal makes AV2 worse (-5.2).
- The dolly half is untested. This says nothing against it.

## contrarian-3: inconclusive, with two missing pieces added
- The rule needs virtual cameras. On the seven natural set-ups neither kill condition holds: model x camera sd .061 (.050 after removing scene sampling noise), and rank agreement of one set with the others runs from -.67 to .67.
- **Less confounded measure.** e without focal minus e with true focal cancels size bias and ground truth: model x camera sd .044, camera sd .061. Still above .03, though content can still affect the focal guess.
- **Selection step, natural version.** Weights fitted on six sets (dev half), scored on the seventh (judge half): -0.2, interval over sets [-9.4, 6.8]; with a worst-set term -0.4 [-6.7, 6.5]. The bar was 4. This uses the mean of the members' e, not the exact ensemble.
- **Stage 1.** 21 published no-focal runs, 210 pairs: 167 differ clearly when scenes are resampled, 78 of those when sets are resampled too. Mean of four against MetricAnything: 11.8 [-4.1, 26.9] over sets, close to the idea's own 12.4 [-1.5, 26.5].
- So it is a useful warning about intervals, not a way to lower error. A "set" is a dataset, not only a camera.

`check.py` ran twice, so the log holds 18 "check" lines for 9 distinct scores.
