# Deshrink: are predictions pulled to a typical distance, and does pushing them back help?

All four ideas are **killed** under their written rules. Exposed data only. Protocol: no intrinsics, raw scale, |e| per scene, family, then families; leave one family out; fitted on dev, applied to judge. Plan in `PLAN.md`, full numbers in `result_dev.json` and `result_judge.json`, logs in `dev.log` and `judge.log`.

Scenes: 9-family table dev 931, judge 928 (ETH3D 6/4, ARKit 10/10, AV2 10/10, NYUv2 327/327, KITTI 14/14, iBims 50/50, DDAD 500/500, DIODE 10/10, HAMMER 4/3). weak-supervision-3: pack only, dev 26, judge 24.

## Macro gain over the frozen ensemble, % [95% scene bootstrap]
| Method | dev | judge |
|---|---|---|
| error-model-2 (clip .15) | +1.1 [-5.3, +5.9] | +0.6 [-2.8, +3.5] |
| contrarian-1 (clip .4) | -0.5 [-4.2, +2.5] | -1.1 [-6.3, +3.2] |
| control: constant shift | -0.3 [-2.3, +1.3] | -1.2 [-2.8, +0.1] |
| control: stretch without v | -1.4 [-4.6, +1.1] | -0.8 [-3.0, +0.9] |
| control: v shuffled (.15 / .4) | -4.0 / -6.9 | -4.8 / -5.1 |
| error-model-2, HAMMER removed | -4.0 [-5.9, -2.0] | -6.0 [-8.2, -3.7] |
| contrarian-1, HAMMER removed | -3.7 [-5.7, -1.7] | -4.0 [-6.6, -1.1] |
| contrarian-1, scored without empty tables | +0.2 [-3.2, +3.4] | -1.7 [-7.0, +2.8] |
| driver-16 (stretch per scene type) | -3.3 [-11.2, +2.8] | -3.0 [-7.9, +0.6] |
| control: constant per type | -1.8 [-4.4, +0.3] | -1.7 [-3.9, +0.0] |
| weak-supervision-3 curve (4 families) | +12.8 [+7.6, +17.7] | +14.3 [+10.5, +17.6] |
| control: constant | -5.5 [-13.7, +0.4] | -5.1 [-9.7, -0.4] |
| control: linear in u | +1.2 [-7.6, +8.0] | +11.1 [+6.3, +15.5] |

## Per family, judge, gain %
| Family | em2 | c1 | d16 |
|---|---:|---:|---:|
| ETH3D | +6.3 | -3.5 | -9.0 |
| ARKit | +5.3 | +4.2 | +7.0 |
| AV2 | -0.5 | -0.4 | -29.8 |
| NYUv2 | +3.4 | +2.6 | -3.0 |
| KITTI | -2.5 | -1.9 | -2.8 |
| iBims-1 | -8.4 | +1.8 | -15.2 |
| DDAD | -2.0 | -1.1 | -0.7 |
| DIODE | -13.4 | -16.1 | -8.8 |
| HAMMER | +13.0 | +7.7 | +10.5 |

| weak-supervision-3 (judge) | scenes | |e| base | curve | linear |
|---|---:|---:|---:|---:|
| ARKit | 10 | .092 | .065 (+29.5 [17.8, 38.2]) | .068 |
| ETH3D indoor | 2 | .115 | .100 (+12.7) | .090 |
| ETH3D outdoor | 2 | .116 | .108 (+7.1) | .099 |
| AV2 | 10 | .023 | .023 (-1.6) | .050 |

## Slopes (judge, computed once; above 1 means predictions are pulled inward)
| Quantity | slope [95%] |
|---|---|
| em2 step 1, ETH3D / ARKit / AV2 | 1.057 [0.66, 1.14] / 1.002 [0.95, 1.08] / 0.955 [0.84, 1.00] |
| em2 step 1, pooled | 1.026 [0.90, 1.08] (dev 1.008 [0.92, 1.07]) |
| driver-16, indoor | 1.044 [0.99, 1.10] (dev 1.051 [0.99, 1.11]); with family intercepts 0.936 [0.86, 0.97] |
| driver-16, outdoor | 1.016 [0.98, 1.03] (dev 1.006 [0.94, 1.04]); with family intercepts 1.004 [0.93, 1.04] |

## Verdicts
- **error-model-2: killed** at step 1 (pooled interval includes 1) and at step 3 (gain under 5%, interval includes 0, DIODE and iBims worse beyond the limit).
- **contrarian-1: killed.** Gain under 4% and negative, negative without HAMMER, DIODE 16% worse. k was positive in every fold. But the fitted centre is about 48 m, so for nearly every image it just moves disputed images nearer. It is not a pull toward a typical distance being undone.
- **driver-16: killed.** Both slope intervals include 1 and the gain is negative.
- **weak-supervision-3: killed on one rule only.** The fitted onset is 16.3 m (ETH3D+AV2) against 0.37 m (ARKit+AV2), far over the factor of 2. The third fit sits on the 0.2 m bound. The other conditions were met on judge. The curve's lead over the linear control (3.6% macro; bar 3%) comes only from leaving AV2 alone; the line is better on both ETH3D parts. On ARKit the "curve" is in practice a straight ramp below 16 m. So the near-range curve with a definite onset is not supported.

## What is left of the weak-supervision-3 numbers
ARKit improves by 26 to 30% when the correction is fitted on ETH3D and AV2. That is one family, and the linear control gets 22 to 26%. Treat it as "ARKit reads too far, and a mild correction from other data goes the right way", not as a measured curve. With a focus-like target (centre distance with 10% noise, dev only) the macro gain was +10.6 [-2.7, +20.4] and ETH3D indoor only +1.4.

## Caveats
- **One definition changed after the first dev run.** Whole-map member medians include sky, which inflated member variance on AV2 about 100-fold. Pack rows now use truth pixel locations. The first run gave -5.0% for em2 and contrarian-1 (`dev_fullmap.log`), so the verdict does not depend on it.
- Public-row member sizes are rebuilt from MoGe-2's median plus published error differences. On ETH3D dev the median absolute difference from the direct value was .018 (whole-map version).
- Public-row base is the mean of member errors, not a per-pixel ensemble. ETH3D comes from the pack.
- driver-16 was given the true indoor/outdoor label.
- em2 and contrarian-1 are nearly the same method. Do not count them as two independent failures.
- HAMMER gains in em2 and c1 are real on these scenes (3 judge scenes) but removing HAMMER turns both negative.
- Judge looks logged by this folder: 14 (error-model-2 5, contrarian-1 4, driver-16 2, weak-supervision-3 3), one main call each and the rest controls or required sensitivities.
- Run on dev only, never on judge: the pack-only step 2, the 20-seed shuffle and the focus mimic.
