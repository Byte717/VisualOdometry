# per-pixel-size: driver-6 and driver-15
Exposed data only. Method frozen in `PLAN.md`; `python test.py dev|judge` writes `dev.json`, `judge.json`. Numbers below are judge half unless marked. No intrinsics.
Ideas tried in round 3: 51, so a pass here is a ticket to a registered test, not a result.

## driver-6: does ln(Z/f) have less error than ln Z?  Verdict: survived, at the bare minimum (4 of 7)
MoGe-2, own predicted focal against true focal. Spread = scene-weighted sd of the per-image error.

| set | scenes dev / judge | sd ln Z | sd ln Z/f | reduction % [95% scene bootstrap] | dev reduction % |
|---|---:|---:|---:|---:|---:|
| DDAD | 500 / 500 | .159 | .074 | 53.5 [49.0, 57.7] | 51.6 |
| KITTI | 14 / 14 | .089 | .051 | 43.0 [18.8, 63.8] | 61.8 |
| iBims-1 | 50 / 50 | .207 | .147 | 29.0 [14.1, 35.3] | 35.6 |
| NYUv2 | 327 / 327 | .080 | .066 | 17.7 [10.5, 23.7] | 13.8 |
| HAMMER | 4 / 3 | .293 | .263 | 9.9 [-15.1, 53.2] | 2.0 |
| DIODE | 10 / 10 | .193 | .177 | 8.4 [0.5, 24.3] | 0.5 |
| ETH3D | 6 / 4 | .126 | .124 | 2.1 [-11.9, 13.5] | 5.4 |

4 of 7 sets reach 10% (rule: at least 4).

Mean |e|, ln(Z/f) times true focal against raw MoGe-2: .147 to .094, +35.7% [19.9, 48.1]. By set: KITTI 82, DDAD 50, iBims-1 37, DIODE 28, NYUv2 14, HAMMER 14, ETH3D 2 (dev: HAMMER -13, ETH3D -1).

Video packs, ensemble (error of ln Z/f uses the members' mean log focal error): reduction ETH3D-indoor 22%, ETH3D-outdoor 8%, ARKit -1% [-9, 8], Argoverse2 31%. Only 2 of 4 reach 10%. Scenes: ETH3D 3+3 dev / 2+2 judge, ARKit 10 / 10, AV2 10 / 10.

**What it means.** This is mostly the known coupling of MoGe-2's depth to its focal guess. On dev, ln(Z/f) times true focal (.094) is about the same as MoGe-2 simply given the true focal (.092; difference 1.8% [-1.1, 5.2]; `dev_ref_moge2_withK.json`). So the test does not show that a metres-per-pixel target beats ordinary focal conditioning, and it needs a measured focal to pay off. It gives no gain over the baseline ensemble by itself.

## driver-15: AbsRel readout shifted by ensemble spread.  Verdict: killed
| judge half, 4 video families, leave one family out | raw AbsRel | gain % | mean \|e\| | gain % |
|---|---:|---:|---:|---:|
| ensemble | .2018 | | .0864 | |
| shift -k s^2 (the idea) | .2205 | **-9.3 [-34.2, 8.4]** | .1697 | -96 [-208, 6] |
| control: constant shift | .1801 | 10.7 [8.7, 14.0] | .0828 | 4.1 [-2.6, 10.5] |

Per family AbsRel gain, idea: ETH3D-outdoor -69, ETH3D-indoor +10, ARKit +10, AV2 +1. Dev had passed (+11.8 [1.9, 23.8]) and did not repeat.
Fitted k is 7.6 to 10.4 (theory for a calibrated spread is 1). On dev, a few ETH3D `electro` images with s up to 2.2 are pushed to near-zero depth; the judge ETH3D-outdoor result shows the same pattern of damage (not inspected image by image).
The constant control is a global offset, not the idea; its |e| on AV2 goes .023 to .079, so it is not proposed as a method.

## Caveats
- DDAD, NYUv2 and iBims-1 count each image as its own scene, so their intervals are too narrow.
- HAMMER misses the 10% line by 0.05 points and has 3 judge scenes; the count of 4 does not depend on it, but it has no spare set either.
- driver-6 uses the project's MoGe-2 rerun (`records('bench/..')`) for both e and focal; no saved focal exists for other models on the seven benchmarks. 2,183 judge images, none missing.
- "Using each model's own focal and the true focal" is read as: predicted Z / predicted f against true Z / true f.
- driver-15 AbsRel is over 4,000 or fewer truth samples per image with nearest-pixel lookup in low-resolution maps, so it is not the full-resolution AbsRel. AV2's high base AbsRel (.41) against low |e| means outlier samples dominate it. 938 judge images, no non-finite samples. It was not run on the seven benchmarks (no per-pixel ensemble there).
- Judge looks logged: driver-6 one, driver-15 two (idea and control). The spreads and the |e| columns for driver-15 were computed once in the same runs.
