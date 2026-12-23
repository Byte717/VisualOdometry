# physics-2: right-angle focal from inverse-depth planes. KILLED on dev (judge half not used)

**Question.** Does a right angle between planes in the ensemble's depth give a better focal than the ensemble's camera output, and does that lower scale error?

**Method.** See PLAN.md and test.py. Dev half: 1,034 images; scenes ARKit 10, Argoverse2 10, ETH3D indoor 3, outdoor 3 (judge half: 10, 10, 2, 2). Common pack, raw e, no intrinsics unless stated. Nominal tolerance .01, sigma .05. No images dropped; rejected images keep the baseline.

**Solver check.** On a synthetic three-plane scene the right-angle focal is exact (ln error .0003).

| dev, nominal | ARKit | AV2 | ETH-in | ETH-out | all / macro |
|---|---|---|---|---|---|
| Oracle (truth) acceptance | .77 | .12 | .81 | .95 | .55 |
| Oracle sd ln f, right-angle (limit .05) | .129 | .176 | .239 | .181 | .168 |
| same, robust (MAD) sd | .066 | .153 | .081 | .052 | .069 |
| Ensemble-depth acceptance | .80 | .005 (2 images) | .82 | .75 | .49 |
| mean abs ln focal error, ensemble (accepted) | .041 | (n=2) | .049 | .113 | .057 |
| mean abs ln focal error, fused (accepted) | .060 | (n=2) | .045 | .116 | .079 |
| follow slope (1 = copies the given focal) | 1.09 | (n=2) | 1.02 | .27 | .56 |
| base mean abs e | .1254 | .0269 | .0789 | .1516 | .0957 |
| with fused focal | .1341 | .0272 | .0821 | .1515 | .0987 |
| gain % [95% scene bootstrap] | -6.9 [-11.8, -3.8] | -0.9 [-2.8, 0.0] | -4.0 [-9.5, -0.3] | +0.1 [-5.1, +1.8] | -3.1 [-5.6, -1.5] |
| control: TRUE focal on the same accepted images, gain % | +12.1 | +0.3 | -7.9 | +43.9 | +19.7 [4.8, 28.9] |

The "all" column for focal errors pools images with AV2 contributing only its 2 accepted ones; read the per-family values.

**Kill rules.**
- Oracle sd > .05: fails (.129 to .239 by family).
- ARKit acceptance < 30%: passes (80%).
- Error correlation > .6: passes (.30 pooled, .36 ARKit; AV2's .96 is from 2 images).
- Fused focal 15% better: fails (worse: .079 vs .057).
- ARKit |e| 4% better: fails (-6.9%).

**Settings.** Six dev settings (tolerance .01/.02, sigma .03/.05/.1) all made ARKit worse (-4% to -12%) and macro worse (-1.8% to -5.4%). Fused ARKit focal error was above the ensemble's in all six.

**Circularity.** On ARKit and ETH3D indoor the recovered focal moves one-for-one with the focal the models were given (slope 1.0 to 1.1 at nominal), so there the planes are square at whatever focal produced them. ETH3D outdoor follows less (.27) but its fused focal is no better than the ensemble's.

**What the oracle could and could not test.**
- Could: on real geometry, with pairs chosen near 90 deg around the ensemble focal, planes from truth samples do not pin the focal to .05 across families. The typical error is moderate (robust sd .05 to .08 outside AV2) with a heavy tail, probably pairs that are not truly perpendicular.
- Could not: 4,000 sparse samples give noisy, patchy planes; AV2 lidar is mostly ground and scan lines, so its oracle says little. It is not a dense-truth upper bound.
- More generous subset (truth data alone give sd <= .07): pooled sd .095 to .152 across sigma, ARKit .10 to .15, still over .05; ETH3D outdoor reaches .03 to .048 (n = 9 to 74) and indoor .04 at sigma .1 (n = 13). So ETH3D alone could pass the oracle there. That is one family's geometry, not a general result.

**Caveats.**
- The members were not rerun with the new focal; the depth change uses a slope (.65 to .75) from other datasets.
- The prior sd s0 comes from other datasets and is badly matched: ARKit gets .095 although its dev ensemble focal sd is .042; ETH3D gets .043 (below .07, so any gated pair is accepted) although its sd is about .10 to .12. A better s0 would not fix the right-angle estimate itself, which is less accurate than f0 on ARKit.
- No KITTI or DDAD in the pack. PLAN.md was written after the dev runs; no judge-half look was made.
- dev.log stops at a numerical crash in the tolerance .02 pass (singular plane sample). The guard was fixed and those settings are in check.log.

**Verdict.** Killed. Files: test.py (dev), check.py (synthetic, other settings), final_dev.py (result.json), dev.log, check.log.
